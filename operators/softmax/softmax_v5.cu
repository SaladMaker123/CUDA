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
constexpr int MAX_COLS = 1024;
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
// V5: Warp-per-row + Register Caching
template<int VEC, int ITEMS_PER_THREAD>
__global__ void softmaxV5Kernel(
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t M,
    int64_t N
)
{
    static_assert(VEC == 1 || VEC == 2);
    static_assert(ITEMS_PER_THREAD % VEC == 0);
    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warpId = tid / WARP_SIZE;
    int64_t row = static_cast<int64_t>(blockIdx.x) * NUM_WARPS + warpId;
    if(row >= M)
    {
        return;
    }
    const __half* XRow = X + row * N;
    __half* YRow = Y + row * N;
    float buf[ITEMS_PER_THREAD];
    // STEP 1: Load, cache and local max
    float localMax = -CUDART_INF_F;
    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; i += VEC)
    {
        int64_t col = lane * VEC + i * WARP_SIZE;
        if constexpr(VEC == 2)
        {
            float x0 = -CUDART_INF_F;
            float x1 = -CUDART_INF_F;
            if(col < N)
            {
                __half2 h =*reinterpret_cast<const __half2*>(XRow + col);
                float2 x = __half22float2(h);
                x0 = x.x;
                x1 = x.y;
            }
            buf[i] = x0;
            buf[i + 1] = x1;
            localMax = fmaxf(localMax,fmaxf(x0, x1));
        }
        else
        {
            float x = -CUDART_INF_F;
            if(col < N)
            {
                x = __half2float(XRow[col]);
            }
            buf[i] = x;
            localMax = fmaxf(localMax, x);
        }
    }
    // STEP 2: Warp max reduction and broadcast
    localMax = warpReduceMax(localMax);
    float rowMax = __shfl_sync(FULL_MASK, localMax, 0);
    // STEP 3: Compute and cache exponential
    float localSum = 0.0f;
    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; ++i)
    {
        float e = expf(buf[i] - rowMax);
        buf[i] = e;
        localSum += e;
    }
    // STEP 4: Warp sum reduction and broadcast
    localSum = warpReduceSum(localSum);
    float rowSum = __shfl_sync(FULL_MASK, localSum, 0);
    float invSum = 1.0f / rowSum;
    // STEP 5: Normalize and store
    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; i += VEC)
    {
        int64_t col = lane * VEC + i * WARP_SIZE;
        if(col < N)
        {
            if constexpr(VEC == 2)
            {
                float y0 = buf[i] * invSum;
                float y1 = buf[i + 1] * invSum;

                __half2 y = __floats2half2_rn(y0, y1);
                *reinterpret_cast<__half2*>(YRow + col) = y;
            }
            else
            {
                float y = buf[i] * invSum;
                YRow[col] = __float2half_rn(y);
            }
        }
    }

}
// Dispatch ITEMS_PER_THREAD
template<int VEC>
static void launchSoftmaxV5(
    const __half* X,
    __half* Y,
    int64_t M,
    int64_t N,
    dim3 grid,
    dim3 block,
    cudaStream_t stream
)
{
    if constexpr(VEC == 1)
    {
        if(N <= WARP_SIZE)
        {
            softmaxV5Kernel<VEC, 1>
                <<<grid, block, 0, stream>>>(
                    X, Y, M, N
                );

            return;
        }
    }

    if(N <= WARP_SIZE * 2)
    {
        softmaxV5Kernel<VEC, 2>
            <<<grid, block, 0, stream>>>(
                X, Y, M, N
            );
    }
    else if(N <= WARP_SIZE * 4)
    {
        softmaxV5Kernel<VEC, 4>
            <<<grid, block, 0, stream>>>(
                X, Y, M, N
            );
    }
    else if(N <= WARP_SIZE * 8)
    {
        softmaxV5Kernel<VEC, 8>
            <<<grid, block, 0, stream>>>(
                X, Y, M, N
            );
    }
    else if(N <= WARP_SIZE * 16)
    {
        softmaxV5Kernel<VEC, 16>
            <<<grid, block, 0, stream>>>(
                X, Y, M, N
            );
    }
    else
    {
        softmaxV5Kernel<VEC, 32>
            <<<grid, block, 0, stream>>>(
                X, Y, M, N
            );
    }
}


// Launcher
at::Tensor softmaxV5(at::Tensor X)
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


    // STEP 4: Long-row fallback
    if(N > MAX_COLS)
    {
        return softmaxV2(X);
    }


    // STEP 5: Allocate output
    auto Y = at::empty_like(X);


    // STEP 6: Calculate grid size
    int64_t gridSize = (M - 1) / NUM_WARPS + 1;

    TORCH_CHECK(
        gridSize <= std::numeric_limits<int>::max(),
        "Grid size is too large"
    );

    dim3 block(BLOCK_SIZE);
    dim3 grid(static_cast<unsigned int>(gridSize));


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
        launchSoftmaxV5<2>(
            XPtr,
            YPtr,
            M,
            N,
            grid,
            block,
            stream
        );
    }
    else
    {
        launchSoftmaxV5<1>(
            XPtr,
            YPtr,
            M,
            N,
            grid,
            block,
            stream
        );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}
