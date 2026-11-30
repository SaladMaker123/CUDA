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
// V2 fallback
at::Tensor rmsnormV2(
    at::Tensor X,
    at::Tensor W,
    double eps
);
// Warp-level reduction
static __device__ __forceinline__ float warpReduceSum(float sum)
{
    for(int offset = WARP_SIZE / 2;offset > 0;offset /= 2)
    {
        sum += __shfl_down_sync(FULL_MASK,sum,offset);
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
        float blockSum = lane < NUM_WARPS? sSum[lane] : 0.0f;
        blockSum = warpReduceSum(blockSum);
        if(lane == 0)
        {
            sSum[0] = rsqrtf(blockSum / static_cast<float>(N) + eps);
        }
    }
    __syncthreads();
    return sSum[0];
}
// RMSNorm V3: FP32 float4
__global__ void rmsnormV3Float4Kernel(
    const float4* X,
    const float4* W,
    float4* Y,
    int N,
    float eps
)
{
    constexpr int VEC = 4;
    int tid = threadIdx.x;
    int row = blockIdx.x;
    int numVecs = N / VEC;
    int64_t rowOffset = static_cast<int64_t>(row) * numVecs;
    __shared__ float sSum[NUM_WARPS];
    // STEP 1: Vectorized sum of squares
    float sum = 0.0f;
    for(int vecCol = tid;vecCol < numVecs;vecCol += BLOCK_SIZE)
    {
        float4 value = X[rowOffset + vecCol];
        sum += value.x * value.x;
        sum += value.y * value.y;
        sum += value.z * value.z;
        sum += value.w * value.w;
    }
    // STEP 2: Two-level warp reduction
    float invRms = blockReduceInvRms(sum,sSum,N,eps);
    // STEP 3: Vectorized normalization and store
    for(int vecCol = tid;vecCol < numVecs;vecCol += BLOCK_SIZE)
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
// RMSNorm V3: FP16 half2
__global__ void rmsnormV3Half2Kernel(
    const __half2* X,
    const __half2* W,
    __half2* Y,
    int N,
    float eps
)
{
    constexpr int VEC = 2;
    int tid = threadIdx.x;
    int row = blockIdx.x;
    int numVecs = N / VEC;

    int64_t rowOffset = static_cast<int64_t>(row) * numVecs;
    __shared__ float sSum[NUM_WARPS];
    // STEP 1: Vectorized sum of squares
    float sum = 0.0f;
    for(int vecCol = tid;vecCol < numVecs; vecCol += BLOCK_SIZE)
    {
        __half2 value = X[rowOffset + vecCol];

        float2 data = __half22float2(value);

        sum += data.x * data.x;
        sum += data.y * data.y;
    }
    // STEP 2: Two-level warp reduction
    float invRms = blockReduceInvRms(sum, sSum, N, eps);
    // STEP 3: Vectorized normalization and store
    for(int vecCol = tid;vecCol < numVecs;vecCol += BLOCK_SIZE)
    {
        float2 value = __half22float2(X[rowOffset + vecCol]);
        float2 weight = __half22float2(W[vecCol]);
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
at::Tensor rmsnormV3(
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

    // STEP 4: Check vectorization requirements
    bool isHalf = X.scalar_type() == at::kHalf;

    int VEC = isHalf ? 2 : 4;

    std::size_t alignment = isHalf
                          ? alignof(__half2)
                          : alignof(float4);

    bool canVectorize =
        N % VEC == 0 &&
        isAligned(X.data_ptr(), alignment) &&
        isAligned(W.data_ptr(), alignment);

    // Fall back to scalar V2
    if(!canVectorize)
    {
        return rmsnormV2(X, W, eps);
    }

    // STEP 5: Allocate output tensor
    auto Y = at::empty_like(X);

    if(!isAligned(Y.data_ptr(), alignment))
    {
        return rmsnormV2(X, W, eps);
    }

    // STEP 6: Get current CUDA stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    // STEP 7: Launch vectorized kernel
    if(isHalf)
    {
        rmsnormV3Half2Kernel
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
                static_cast<float>(eps)
            );
    }
    else
    {
        rmsnormV3Float4Kernel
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
                static_cast<float>(eps)
            );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}
