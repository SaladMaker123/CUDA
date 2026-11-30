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

constexpr int WARP_SIZE = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;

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
template<int BLOCK_SIZE>
static __device__ __forceinline__ float blockReduceInvRms(
    float sum,
    float* sSum,
    int N,
    float eps
)
{
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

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

// FP32 sum of squares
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
static __device__ __forceinline__ __half2 normalizeHalf2(
    __half2 input,
    __half2 scale,
    float invRms
)
{
    float2 value = __half22float2(input);
    float2 weight = __half22float2(scale);

    // Match Qwen2 RMSNorm rounding order
    __half2 normalized = __floats2half2_rn(
        value.x * invRms,
        value.y * invRms
    );

    float2 data = __half22float2(normalized);

    return __floats2half2_rn(
        data.x * weight.x,
        data.y * weight.y
    );
}

// Normalize packed FP16 elements
static __device__ __forceinline__ unsigned int normalizePackedHalf2(
    unsigned int packedValue,
    unsigned int packedWeight,
    float invRms
)
{
    __half2 result = normalizeHalf2(
        unpackHalf2(packedValue),
        unpackHalf2(packedWeight),
        invRms
    );

    return packHalf2(result);
}

// RMSNorm V5: FP16 uint4
template<int BLOCK_SIZE>
__global__ void rmsnormV5Uint4Kernel(
    const uint4* X,
    const uint4* W,
    uint4* Y,
    int N,
    float eps
)
{
    constexpr int VEC = 8;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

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
    float invRms = blockReduceInvRms<BLOCK_SIZE>(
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

        result.x = normalizePackedHalf2(
            value.x, weight.x, invRms
        );

        result.y = normalizePackedHalf2(
            value.y, weight.y, invRms
        );

        result.z = normalizePackedHalf2(
            value.z, weight.z, invRms
        );

        result.w = normalizePackedHalf2(
            value.w, weight.w, invRms
        );

        Y[rowOffset + vecCol] = result;
    }
}

// RMSNorm V5: FP16 half2 fallback
template<int BLOCK_SIZE>
__global__ void rmsnormV5Half2Kernel(
    const __half2* X,
    const __half2* W,
    __half2* Y,
    int N,
    float eps
)
{
    constexpr int VEC = 2;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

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
        __half2 value = X[rowOffset + vecCol];

        float2 data = __half22float2(value);

        sum += data.x * data.x;
        sum += data.y * data.y;
    }

    // STEP 2: Two-level warp reduction
    float invRms = blockReduceInvRms<BLOCK_SIZE>(
        sum, sSum, N, eps
    );

    // STEP 3: Vectorized normalization and store
    for(int vecCol = tid;
        vecCol < numVecs;
        vecCol += BLOCK_SIZE)
    {
        __half2 value = X[rowOffset + vecCol];
        __half2 weight = W[vecCol];

        Y[rowOffset + vecCol] = normalizeHalf2(
            value, weight, invRms
        );
    }
}

// RMSNorm V5: FP32 float4
template<int BLOCK_SIZE>
__global__ void rmsnormV5Float4Kernel(
    const float4* X,
    const float4* W,
    float4* Y,
    int N,
    float eps
)
{
    constexpr int VEC = 4;
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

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
        float4 value = X[rowOffset + vecCol];

        sum += value.x * value.x;
        sum += value.y * value.y;
        sum += value.z * value.z;
        sum += value.w * value.w;
    }

    // STEP 2: Two-level warp reduction
    float invRms = blockReduceInvRms<BLOCK_SIZE>(
        sum, sSum, N, eps
    );

    // STEP 3: Vectorized normalization and store
    for(int vecCol = tid;
        vecCol < numVecs;
        vecCol += BLOCK_SIZE)
    {
        float4 value = X[rowOffset + vecCol];
        float4 weight = W[vecCol];

        float4 result = make_float4(
            value.x * invRms * weight.x,
            value.y * invRms * weight.y,
            value.z * invRms * weight.z,
            value.w * invRms * weight.w
        );

        Y[rowOffset + vecCol] = result;
    }
}

// RMSNorm V5: Scalar fallback
template<typename T, int BLOCK_SIZE>
__global__ void rmsnormV5ScalarKernel(
    const T* X,
    const T* W,
    T* Y,
    int N,
    float eps
)
{
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    int tid = threadIdx.x;
    int row = blockIdx.x;

    int64_t rowOffset =
        static_cast<int64_t>(row) * N;

    __shared__ float sSum[NUM_WARPS];

    // STEP 1: Scalar sum of squares
    float sum = 0.0f;

    for(int64_t col = tid;
        col < N;
        col += BLOCK_SIZE)
    {
        float value = static_cast<float>(
            X[rowOffset + col]
        );

        sum += value * value;
    }

    // STEP 2: Two-level warp reduction
    float invRms = blockReduceInvRms<BLOCK_SIZE>(
        sum, sSum, N, eps
    );

    // STEP 3: Normalization and store
    for(int64_t col = tid;
        col < N;
        col += BLOCK_SIZE)
    {
        float value = static_cast<float>(
            X[rowOffset + col]
        );

        float weight = static_cast<float>(W[col]);

        T normalized = static_cast<T>(
            value * invRms
        );

        Y[rowOffset + col] = static_cast<T>(
            static_cast<float>(normalized) * weight
        );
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

// Vectorization check
static bool canVectorize(
    const at::Tensor& X,
    const at::Tensor& W,
    const at::Tensor& Y,
    int N,
    int VEC,
    std::size_t alignment
)
{
    return N % VEC == 0 &&
           isAligned(X.data_ptr(), alignment) &&
           isAligned(W.data_ptr(), alignment) &&
           isAligned(Y.data_ptr(), alignment);
}

// Launch kernel with selected block size
template<int BLOCK_SIZE>
static void launchRmsnormV5(
    const at::Tensor& X,
    const at::Tensor& W,
    at::Tensor& Y,
    int M,
    int N,
    float eps,
    cudaStream_t stream
)
{
    if(X.scalar_type() == at::kHalf)
    {
        // FP16: 128-bit vectorization
        if(canVectorize(X, W, Y, N, 8, alignof(uint4)))
        {
            rmsnormV5Uint4Kernel<BLOCK_SIZE>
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
                    eps
                );
        }
        // FP16: 32-bit vectorization fallback
        else if(canVectorize(X, W, Y, N, 2, alignof(__half2)))
        {
            rmsnormV5Half2Kernel<BLOCK_SIZE>
                <<<M, BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const __half2*>(
                        X.data_ptr<c10::Half>()
                    ),
                    reinterpret_cast<const __half2*>(
                        W.data_ptr<c10::Half>()
                    ),
                    reinterpret_cast<__half2*>(
                        Y.data_ptr<c10::Half>()
                    ),
                    N,
                    eps
                );
        }
        // FP16: Scalar fallback
        else
        {
            rmsnormV5ScalarKernel<c10::Half, BLOCK_SIZE>
                <<<M, BLOCK_SIZE, 0, stream>>>(
                    X.data_ptr<c10::Half>(),
                    W.data_ptr<c10::Half>(),
                    Y.data_ptr<c10::Half>(),
                    N,
                    eps
                );
        }
    }
    else
    {
        // FP32: 128-bit vectorization
        if(canVectorize(X, W, Y, N, 4, alignof(float4)))
        {
            rmsnormV5Float4Kernel<BLOCK_SIZE>
                <<<M, BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const float4*>(
                        X.data_ptr<float>()
                    ),
                    reinterpret_cast<const float4*>(
                        W.data_ptr<float>()
                    ),
                    reinterpret_cast<float4*>(
                        Y.data_ptr<float>()
                    ),
                    N,
                    eps
                );
        }
        // FP32: Scalar fallback
        else
        {
            rmsnormV5ScalarKernel<float, BLOCK_SIZE>
                <<<M, BLOCK_SIZE, 0, stream>>>(
                    X.data_ptr<float>(),
                    W.data_ptr<float>(),
                    Y.data_ptr<float>(),
                    N,
                    eps
                );
        }
    }
}

// CUDA Launcher
at::Tensor rmsnormV5(
    at::Tensor X,
    at::Tensor W,
    double eps,
    int64_t blockSize
)
{
    // STEP 1: Check block size
    TORCH_CHECK(
        blockSize == 64 ||
        blockSize == 128 ||
        blockSize == 256 ||
        blockSize == 512,
        "Block size must be 64, 128, 256 or 512"
    );

    // STEP 2: Check input tensors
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

    // STEP 3: Get matrix dimensions
    int64_t hiddenSize = X.size(-1);

    TORCH_CHECK(hiddenSize > 0 &&
                hiddenSize <=
                std::numeric_limits<int>::max(),
                "Invalid hidden size");

    TORCH_CHECK(W.numel() == hiddenSize,
                "Weight size must match hidden size");

    int N = static_cast<int>(hiddenSize);

    int64_t rows = X.numel() / N;

    TORCH_CHECK(rows <= std::numeric_limits<int>::max(),
                "Grid size is too large");

    int M = static_cast<int>(rows);

    // STEP 4: Set CUDA device
    const c10::cuda::CUDAGuard deviceGuard(
        X.device()
    );

    // STEP 5: Allocate output tensor
    auto Y = at::empty_like(X);

    if(M == 0)
    {
        return Y;
    }

    // STEP 6: Get current CUDA stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    // STEP 7: Select block size
    switch(blockSize)
    {
        case 64:
            launchRmsnormV5<64>(
                X, W, Y, M, N,
                static_cast<float>(eps), stream
            );
            break;

        case 128:
            launchRmsnormV5<128>(
                X, W, Y, M, N,
                static_cast<float>(eps), stream
            );
            break;

        case 256:
            launchRmsnormV5<256>(
                X, W, Y, M, N,
                static_cast<float>(eps), stream
            );
            break;

        case 512:
            launchRmsnormV5<512>(
                X, W, Y, M, N,
                static_cast<float>(eps), stream
            );
            break;
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}