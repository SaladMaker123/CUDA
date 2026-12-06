#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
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


// V2 fallback
at::Tensor softmaxV2(at::Tensor X);


// Warp max reduction
static __device__ __forceinline__
float warpReduceMax(float val)
{
    for(int stride = WARP_SIZE / 2; stride > 0; stride /= 2)
    {
        val = fmaxf(val, __shfl_down_sync(FULL_MASK, val, stride));
    }

    return val;
}


// Warp sum reduction
static __device__ __forceinline__
float warpReduceSum(float val)
{
    for(int stride = WARP_SIZE / 2; stride > 0; stride /= 2)
    {
        val += __shfl_down_sync(FULL_MASK, val, stride);
    }

    return val;
}


// V4: Shared Memory Layout Optimization
template<int VEC>
__global__ void softmaxV4Kernel(
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t N
)
{
    static_assert(VEC == 1 || VEC == 2);

    int64_t row = blockIdx.x;

    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warpId = tid / WARP_SIZE;

    const __half* XRow = X + row * N;
    __half* YRow = Y + row * N;

    __shared__ float sReduce[NUM_WARPS];

    extern __shared__ float buf[];

    int64_t halfN = N / 2;


    // STEP 1: Load, cache and local max
    float localMax = -CUDART_INF_F;

    for(int64_t col = tid * VEC;
        col < N;
        col += BLOCK_SIZE * VEC)
    {
        if constexpr(VEC == 2)
        {
            int64_t bufIdx = col / VEC;

            __half2 h =
                *reinterpret_cast<const __half2*>(XRow + col);

            float2 x = __half22float2(h);

            buf[bufIdx] = x.x;
            buf[halfN + bufIdx] = x.y;

            localMax = fmaxf(localMax, fmaxf(x.x, x.y));
        }
        else
        {
            float x = __half2float(XRow[col]);

            buf[col] = x;

            localMax = fmaxf(localMax, x);
        }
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
        float val = lane < NUM_WARPS
            ? sReduce[lane]
            : -CUDART_INF_F;

        val = warpReduceMax(val);

        if(lane == 0)
        {
            sReduce[0] = val;
        }
    }

    __syncthreads();

    float rowMax = sReduce[0];

    __syncthreads();


    // STEP 3: Compute and cache exponential
    float localSum = 0.0f;

    for(int64_t col = tid * VEC;
        col < N;
        col += BLOCK_SIZE * VEC)
    {
        if constexpr(VEC == 2)
        {
            int64_t bufIdx = col / VEC;

            float x0 = buf[bufIdx];
            float x1 = buf[halfN + bufIdx];

            float e0 = expf(x0 - rowMax);
            float e1 = expf(x1 - rowMax);

            buf[bufIdx] = e0;
            buf[halfN + bufIdx] = e1;

            localSum += e0;
            localSum += e1;
        }
        else
        {
            float x = buf[col];

            float e = expf(x - rowMax);

            buf[col] = e;

            localSum += e;
        }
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
        float val = lane < NUM_WARPS
            ? sReduce[lane]
            : 0.0f;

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
    for(int64_t col = tid * VEC;
        col < N;
        col += BLOCK_SIZE * VEC)
    {
        if constexpr(VEC == 2)
        {
            int64_t bufIdx = col / VEC;

            float y0 = buf[bufIdx] * invSum;
            float y1 = buf[halfN + bufIdx] * invSum;

            __half2 y = __floats2half2_rn(y0, y1);

            *reinterpret_cast<__half2*>(YRow + col) = y;
        }
        else
        {
            float y = buf[col] * invSum;

            YRow[col] = __float2half_rn(y);
        }
    }
}


// Launcher
at::Tensor softmaxV4(at::Tensor X)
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


    // STEP 3: Check empty input
    if(M == 0 || N == 0)
    {
        return at::empty_like(X);
    }


    // STEP 4: Check shared memory capacity
    int64_t maxSharedBytes =
        at::cuda::getCurrentDeviceProperties()
            ->sharedMemPerBlock;

    constexpr int64_t staticSharedBytes =
        NUM_WARPS * sizeof(float);

    int64_t maxCols =
        (maxSharedBytes - staticSharedBytes)
        / sizeof(float);

    if(N > maxCols)
    {
        return softmaxV2(X);
    }

    size_t sharedBytes = N * sizeof(float);


    // STEP 5: Allocate output
    auto Y = at::empty_like(X);


    // STEP 6: Calculate grid size
    TORCH_CHECK(
        M <= std::numeric_limits<int>::max(),
        "Grid size is too large"
    );

    dim3 block(BLOCK_SIZE);
    dim3 grid(static_cast<unsigned int>(M));


    // STEP 7: Get current CUDA stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();


    // STEP 8: Get pointers
    const __half* XPtr =
        reinterpret_cast<const __half*>(
            X.data_ptr<at::Half>()
        );

    __half* YPtr =
        reinterpret_cast<__half*>(
            Y.data_ptr<at::Half>()
        );


    // STEP 9: Check alignment
    bool isAligned =
        N % 2 == 0 &&
        reinterpret_cast<uintptr_t>(XPtr) % 4 == 0 &&
        reinterpret_cast<uintptr_t>(YPtr) % 4 == 0;


    // STEP 10: Launch kernel
    if(isAligned)
    {
        softmaxV4Kernel<2>
            <<<grid, block, sharedBytes, stream>>>(
                XPtr,
                YPtr,
                N
            );
    }
    else
    {
        softmaxV4Kernel<1>
            <<<grid, block, sharedBytes, stream>>>(
                XPtr,
                YPtr,
                N
            );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}