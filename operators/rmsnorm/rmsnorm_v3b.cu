#include <ATen/ATen.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <limits>

constexpr int BLOCK_SIZE = 256;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
constexpr unsigned int FULL_MASK = 0xffffffffu;

// V3 fallback
at::Tensor rmsnormV3(
    at::Tensor X,
    at::Tensor W,
    double eps
);

// Warp-level reduction
static __device__ __forceinline__ float warpReduceSum(float sum)
{
    for(int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    {
        sum += __shfl_down_sync(FULL_MASK, sum, offset);
    }

    return sum;
}

// Block-level reduction
static __device__ __forceinline__ float blockReduceInvRms(
    float sum,
    float* sSum,
    int N,
    float eps
)
{
    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warp = tid / WARP_SIZE;

    sum = warpReduceSum(sum);

    if(lane == 0)
    {
        sSum[warp] = sum;
    }

    __syncthreads();

    if(warp == 0)
    {
        float blockSum = lane < NUM_WARPS
                       ? sSum[lane]
                       : 0.0f;

        blockSum = warpReduceSum(blockSum);

        if(lane == 0)
        {
            sSum[0] = rsqrtf(
                blockSum / static_cast<float>(N) + eps
            );
        }
    }

    __syncthreads();

    return sSum[0];
}

// Unpack 32-bit data into two FP16 elements
static __device__ __forceinline__ __half2 unpackHalf2(
    unsigned int value
)
{
    __half low = __ushort_as_half(
        static_cast<unsigned short>(value)
    );

    __half high = __ushort_as_half(
        static_cast<unsigned short>(value >> 16)
    );

    return __halves2half2(low, high);
}

// Pack two FP16 elements into 32-bit data
static __device__ __forceinline__ unsigned int packHalf2(
    __half2 value
)
{
    unsigned int low = __half_as_ushort(
        __low2half(value)
    );

    unsigned int high = __half_as_ushort(
        __high2half(value)
    );

    return low | (high << 16);
}

// Accumulate the sum of squares of two FP16 elements
static __device__ __forceinline__ float accumulateHalf2(
    float sum,
    unsigned int packed
)
{
    float2 data = __half22float2(
        unpackHalf2(packed)
    );

    sum += data.x * data.x;
    sum += data.y * data.y;

    return sum;
}

// Normalize two FP16 elements
static __device__ __forceinline__ unsigned int normalizeHalf2(
    unsigned int packedValue,
    unsigned int packedWeight,
    float invRms
)
{
    float2 value = __half22float2(
        unpackHalf2(packedValue)
    );

    float2 weight = __half22float2(
        unpackHalf2(packedWeight)
    );

    // Match Qwen2 RMSNorm rounding order
    __half2 normalized = __floats2half2_rn(
        value.x * invRms,
        value.y * invRms
    );

    float2 data = __half22float2(normalized);

    __half2 result = __floats2half2_rn(
        data.x * weight.x,
        data.y * weight.y
    );

    return packHalf2(result);
}

// RMSNorm V3-B: FP16 128-bit vectorization
__global__ void rmsnormV3BKernel(
    const uint4* X,
    const uint4* W,
    uint4* Y,
    int N,
    float eps
)
{
    constexpr int VEC = 8;

    int tid = threadIdx.x;
    int row = blockIdx.x;

    int numVecs = N / VEC;

    int64_t rowOffset =
        static_cast<int64_t>(row) * numVecs;

    __shared__ float sSum[NUM_WARPS];

    // STEP 1: Vectorized sum of squares
    float sum = 0.0f;

    for(int vecCol = tid;
        vecCol < numVecs;
        vecCol += BLOCK_SIZE)
    {
        uint4 value = X[rowOffset + vecCol];

        sum = accumulateHalf2(sum, value.x);
        sum = accumulateHalf2(sum, value.y);
        sum = accumulateHalf2(sum, value.z);
        sum = accumulateHalf2(sum, value.w);
    }

    // STEP 2: Two-level warp reduction
    float invRms = blockReduceInvRms(
        sum, sSum, N, eps
    );

    // STEP 3: Vectorized normalization and store
    for(int vecCol = tid;
        vecCol < numVecs;
        vecCol += BLOCK_SIZE)
    {
        uint4 value = X[rowOffset + vecCol];
        uint4 weight = W[vecCol];

        uint4 result;

        result.x = normalizeHalf2(
            value.x, weight.x, invRms
        );

        result.y = normalizeHalf2(
            value.y, weight.y, invRms
        );

        result.z = normalizeHalf2(
            value.z, weight.z, invRms
        );

        result.w = normalizeHalf2(
            value.w, weight.w, invRms
        );

        Y[rowOffset + vecCol] = result;
    }
}

// Address alignment check
static bool isAligned(
    const void* ptr,
    std::size_t alignment
)
{
    return reinterpret_cast<std::uintptr_t>(ptr)
           % alignment == 0;
}

// CUDA Launcher
at::Tensor rmsnormV3B(
    at::Tensor X,
    at::Tensor W,
    double eps
)
{
    // STEP 1: Check input tensors
    TORCH_CHECK(X.is_cuda(),
                "X must be a CUDA tensor");

    TORCH_CHECK(W.is_cuda(),
                "W must be a CUDA tensor");

    TORCH_CHECK(X.device() == W.device(),
                "X and W must be on the same device");

    TORCH_CHECK(X.scalar_type() == at::kHalf ||
                X.scalar_type() == at::kFloat,
                "X must be FP16 or FP32");

    TORCH_CHECK(X.scalar_type() == W.scalar_type(),
                "X and W must have the same dtype");

    TORCH_CHECK(X.dim() >= 1,
                "X must have at least one dimension");

    TORCH_CHECK(W.dim() == 1,
                "W must be a 1D tensor");

    TORCH_CHECK(X.is_contiguous(),
                "X must be contiguous");

    TORCH_CHECK(W.is_contiguous(),
                "W must be contiguous");

    TORCH_CHECK(std::isfinite(eps) && eps > 0.0,
                "Epsilon must be finite and positive");

    // STEP 2: Get matrix dimensions
    int64_t hiddenSize = X.size(-1);

    TORCH_CHECK(hiddenSize > 0 &&
                hiddenSize <=
                std::numeric_limits<int>::max(),
                "Invalid hidden size");

    TORCH_CHECK(W.numel() == hiddenSize,
                "Weight size must match hidden size");

    int N = static_cast<int>(hiddenSize);

    int64_t M = X.numel() / N;

    TORCH_CHECK(M <= std::numeric_limits<int>::max(),
                "Grid size is too large");

    // STEP 3: Set CUDA device
    const c10::cuda::CUDAGuard deviceGuard(
        X.device()
    );

    if(M == 0)
    {
        return at::empty_like(X);
    }

    // FP32: reuse V3 float4 kernel
    if(X.scalar_type() == at::kFloat)
    {
        return rmsnormV3(X, W, eps);
    }

    // STEP 4: Check vectorization requirements
    constexpr int VEC = 8;
    constexpr std::size_t ALIGNMENT = alignof(uint4);

    bool canVectorize =
        N % VEC == 0 &&
        isAligned(X.data_ptr(), ALIGNMENT) &&
        isAligned(W.data_ptr(), ALIGNMENT);

    // Fall back to V3
    if(!canVectorize)
    {
        return rmsnormV3(X, W, eps);
    }

    // STEP 5: Allocate output tensor
    auto Y = at::empty_like(X);

    if(!isAligned(Y.data_ptr(), ALIGNMENT))
    {
        return rmsnormV3(X, W, eps);
    }

    // STEP 6: Get current CUDA stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    // STEP 7: Launch vectorized kernel
    rmsnormV3BKernel
        <<<M, BLOCK_SIZE, 0, stream>>>(
            reinterpret_cast<const uint4*>(
                X.data_ptr<c10::Half>()
            ),
            reinterpret_cast<const uint4*>(
                W.data_ptr<c10::Half>()
            ),
            reinterpret_cast<uint4*>(
                Y.data_ptr<c10::Half>()
            ),
            N,
            static_cast<float>(eps)
        );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}