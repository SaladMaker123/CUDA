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

constexpr int ROWS_PER_WARP = 2;
constexpr int ROWS_PER_BLOCK = NUM_WARPS * ROWS_PER_WARP;

constexpr int MAX_COLS = 1024;

constexpr unsigned int FULL_MASK = 0xffffffffu;


// V2 fallback
at::Tensor softmaxV2(at::Tensor X);


// Warp max reduction for two rows
static __device__ __forceinline__
void warpReduceMax(float& val0, float& val1)
{
    #pragma unroll
    for(int stride = WARP_SIZE / 2;
        stride > 0;
        stride /= 2)
    {
        val0 = fmaxf(
            val0,
            __shfl_down_sync(FULL_MASK, val0, stride)
        );

        val1 = fmaxf(
            val1,
            __shfl_down_sync(FULL_MASK, val1, stride)
        );
    }
}


// Warp sum reduction for two rows
static __device__ __forceinline__
void warpReduceSum(float& val0, float& val1)
{
    #pragma unroll
    for(int stride = WARP_SIZE / 2;
        stride > 0;
        stride /= 2)
    {
        val0 += __shfl_down_sync(
            FULL_MASK, val0, stride
        );

        val1 += __shfl_down_sync(
            FULL_MASK, val1, stride
        );
    }
}


// V7: Multi-row Processing + Register Caching
template<int VEC, int ITEMS_PER_THREAD>
__global__ void softmaxV7Kernel(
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

    int64_t row0 =
        static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK
        + warpId * ROWS_PER_WARP;

    int64_t row1 = row0 + 1;

    if(row0 >= M)
    {
        return;
    }

    bool hasRow1 = row1 < M;

    const __half* XRow0 = X + row0 * N;
    const __half* XRow1 =
        hasRow1 ? X + row1 * N : nullptr;

    __half* YRow0 = Y + row0 * N;
    __half* YRow1 =
        hasRow1 ? Y + row1 * N : nullptr;

    float buf0[ITEMS_PER_THREAD];
    float buf1[ITEMS_PER_THREAD];


    // STEP 1: Load, cache and local max
    float localMax0 = -CUDART_INF_F;
    float localMax1 = -CUDART_INF_F;

    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; i += VEC)
    {
        int64_t col = lane * VEC + i * WARP_SIZE;

        if constexpr(VEC == 2)
        {
            float2 x0 = make_float2(
                -CUDART_INF_F, -CUDART_INF_F
            );

            float2 x1 = make_float2(
                -CUDART_INF_F, -CUDART_INF_F
            );

            if(col < N)
            {
                __half2 h0 =
                    *reinterpret_cast<const __half2*>(
                        XRow0 + col
                    );

                x0 = __half22float2(h0);

                if(hasRow1)
                {
                    __half2 h1 =
                        *reinterpret_cast<const __half2*>(
                            XRow1 + col
                        );

                    x1 = __half22float2(h1);
                }
            }

            buf0[i] = x0.x;
            buf0[i + 1] = x0.y;

            buf1[i] = x1.x;
            buf1[i + 1] = x1.y;

            localMax0 = fmaxf(
                localMax0,
                fmaxf(x0.x, x0.y)
            );

            localMax1 = fmaxf(
                localMax1,
                fmaxf(x1.x, x1.y)
            );
        }
        else
        {
            float x0 = -CUDART_INF_F;
            float x1 = -CUDART_INF_F;

            if(col < N)
            {
                x0 = __half2float(XRow0[col]);

                if(hasRow1)
                {
                    x1 = __half2float(XRow1[col]);
                }
            }

            buf0[i] = x0;
            buf1[i] = x1;

            localMax0 = fmaxf(localMax0, x0);
            localMax1 = fmaxf(localMax1, x1);
        }
    }


    // STEP 2: Warp max reduction and broadcast
    warpReduceMax(localMax0, localMax1);

    float rowMax0 =
        __shfl_sync(FULL_MASK, localMax0, 0);

    float rowMax1 =
        __shfl_sync(FULL_MASK, localMax1, 0);


    // STEP 3: Compute and cache exponential
    float localSum0 = 0.0f;
    float localSum1 = 0.0f;

    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; ++i)
    {
        float e0 = expf(buf0[i] - rowMax0);

        float e1 = hasRow1
            ? expf(buf1[i] - rowMax1)
            : 0.0f;

        buf0[i] = e0;
        buf1[i] = e1;

        localSum0 += e0;
        localSum1 += e1;
    }


    // STEP 4: Warp sum reduction and broadcast
    warpReduceSum(localSum0, localSum1);

    float rowSum0 =
        __shfl_sync(FULL_MASK, localSum0, 0);

    float rowSum1 =
        __shfl_sync(FULL_MASK, localSum1, 0);

    float invSum0 = 1.0f / rowSum0;

    float invSum1 = hasRow1
        ? 1.0f / rowSum1
        : 0.0f;


    // STEP 5: Normalize and store
    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; i += VEC)
    {
        int64_t col = lane * VEC + i * WARP_SIZE;

        if(col < N)
        {
            if constexpr(VEC == 2)
            {
                float y00 = buf0[i] * invSum0;
                float y01 = buf0[i + 1] * invSum0;

                __half2 y0 =
                    __floats2half2_rn(y00, y01);

                *reinterpret_cast<__half2*>(
                    YRow0 + col
                ) = y0;

                if(hasRow1)
                {
                    float y10 = buf1[i] * invSum1;
                    float y11 = buf1[i + 1] * invSum1;

                    __half2 y1 =
                        __floats2half2_rn(y10, y11);

                    *reinterpret_cast<__half2*>(
                        YRow1 + col
                    ) = y1;
                }
            }
            else
            {
                float y0 = buf0[i] * invSum0;

                YRow0[col] = __float2half_rn(y0);

                if(hasRow1)
                {
                    float y1 = buf1[i] * invSum1;

                    YRow1[col] = __float2half_rn(y1);
                }
            }
        }
    }
}


// Dispatch ITEMS_PER_THREAD
template<int VEC>
static void launchSoftmaxV7(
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
            softmaxV7Kernel<VEC, 1>
                <<<grid, block, 0, stream>>>(
                    X, Y, M, N
                );

            return;
        }
    }

    if(N <= WARP_SIZE * 2)
    {
        softmaxV7Kernel<VEC, 2>
            <<<grid, block, 0, stream>>>(
                X, Y, M, N
            );
    }
    else if(N <= WARP_SIZE * 4)
    {
        softmaxV7Kernel<VEC, 4>
            <<<grid, block, 0, stream>>>(
                X, Y, M, N
            );
    }
    else if(N <= WARP_SIZE * 8)
    {
        softmaxV7Kernel<VEC, 8>
            <<<grid, block, 0, stream>>>(
                X, Y, M, N
            );
    }
    else if(N <= WARP_SIZE * 16)
    {
        softmaxV7Kernel<VEC, 16>
            <<<grid, block, 0, stream>>>(
                X, Y, M, N
            );
    }
    else
    {
        softmaxV7Kernel<VEC, 32>
            <<<grid, block, 0, stream>>>(
                X, Y, M, N
            );
    }
}


// Launcher
at::Tensor softmaxV7(at::Tensor X)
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
    int64_t gridSize =
        (M - 1) / ROWS_PER_BLOCK + 1;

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
        launchSoftmaxV7<2>(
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
        launchSoftmaxV7<1>(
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