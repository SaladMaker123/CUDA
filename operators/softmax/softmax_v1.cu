#include <ATen/ATen.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <limits>

constexpr int BLOCK_SIZE = 256;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
constexpr unsigned int FULL_MASK = 0xffffffffu;
// Warp max reduction
static __device__ __forceinline__ 
float warpReduceMax(float val)
{
    for(int stride = WARP_SIZE / 2;stride > 0;stride /= 2)
    {
        val = fmaxf(val,__shfl_down_sync(FULL_MASK,val,stride));
    }
    return val;
}
// Warp sum reduction
static __device__ __forceinline__
float warpReduceSum(float val)
{
    for(int stride = WARP_SIZE / 2;stride > 0;stride /= 2)
    {
        val += __shfl_down_sync(FULL_MASK,val,stride);
    }
    return val;
}
// V1: Warp Shuffle Reduction
__global__ void softmaxV1Kernel(
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t N
)
{
    int64_t row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warpId = tid / WARP_SIZE;

    const __half* XRow = X + row * N;
    __half* YRow = Y + row * N;
    __shared__ float sReduce[NUM_WARPS];

    // STEP 1: Local max
    float localMax = -CUDART_INF_F;
    for(int64_t col = tid;col < N;col += BLOCK_SIZE)
    {
        float x = __half2float(XRow[col]);
        localMax = fmaxf(localMax,x);
    }
    // STEP 2: Warp + Block max reduction
    localMax = warpReduceMax(localMax);
    if(lane == 0)
    {
        sReduce[warpId] = localMax;
    }
    __syncthreads();
    if(warpId == 0)
    {
        float val = lane < NUM_WARPS ? sReduce[lane] : -CUDART_INF_F;
        val = warpReduceMax(val);
        if(lane == 0)
        {
            sReduce[0] = val;
        }
    }
    __syncthreads();
    float rowMax = sReduce[0];
    __syncthreads();
    // STEP 3: Local exponential sum
    float localSum = 0.0f;
    for(int64_t col = tid;col < N;col += BLOCK_SIZE)
    {
        float x = __half2float(XRow[col]);
        localSum += expf(x - rowMax);
    }
    // STEP 4: Warp + Block sum reduction
    localSum = warpReduceSum(localSum);
    if(lane == 0)
    {
        sReduce[warpId] = localSum;
    }
    __syncthreads();
    if(warpId == 0)
    {
        float val = lane < NUM_WARPS ? sReduce[lane] : 0.0f;
        val = warpReduceSum(val);
        if(lane == 0)
        {
            sReduce[0] = val;
        }
    }
    __syncthreads();
    float rowSum = sReduce[0];
    float invSum = 1.0f / rowSum;
    // STEP 5: Normalize and store
    for(int64_t col = tid;col < N;col += BLOCK_SIZE)
    {
        float x = __half2float(XRow[col]);
        float y = expf(x - rowMax) * invSum;
        YRow[col] = __float2half_rn(y);
    }
}
// Launcher
at::Tensor softmaxV1(at::Tensor X)
{
    // STEP 1: Check input
    TORCH_CHECK(
        X.is_cuda(),
        "X must be a CUDA tensor"
    );

    TORCH_CHECK(
        X.scalar_type() == at::kHalf,
        "Only FP16 is supported"
    );

    TORCH_CHECK(
        X.dim() == 2,
        "X must have shape [M, N]"
    );

    TORCH_CHECK(
        X.is_contiguous(),
        "X must be contiguous"
    );

    int64_t M = X.size(0);
    int64_t N = X.size(1);


    // STEP 2: Set CUDA device
    const c10::cuda::CUDAGuard deviceGuard(
        X.device()
    );


    // STEP 3: Allocate output
    auto Y = at::empty_like(X);

    if(M == 0 || N == 0)
    {
        return Y;
    }


    // STEP 4: Calculate grid size
    TORCH_CHECK(
        M <= std::numeric_limits<int>::max(),
        "Grid size is too large"
    );

    dim3 block(BLOCK_SIZE);
    dim3 grid(static_cast<unsigned int>(M));


    // STEP 5: Get current CUDA stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();


    // STEP 6: Launch kernel
    softmaxV1Kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(
            X.data_ptr<at::Half>()
        ),
        reinterpret_cast<__half*>(
            Y.data_ptr<at::Half>()
        ),
        N
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}
