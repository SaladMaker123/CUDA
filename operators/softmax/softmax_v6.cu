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
constexpr int MAX_COLS = 1024;

constexpr unsigned int FULL_MASK = 0xffffffffu;
// V2 fallback
at::Tensor softmaxV2(at::Tensor X);
// Group max reduction
template<int GROUP_SIZE>
static __device__ __forceinline__
float groupReduceMax(float val,unsigned int groupMask)
{
    #pragma unroll
    for(int stride = GROUP_SIZE / 2;stride > 0; stride /= 2)
    {
        val = fmaxf(val,__shfl_down_sync(groupMask,val,stride,GROUP_SIZE));
    }
    return val;
}
// Group sum reduction
template<int GROUP_SIZE>
static __device__ __forceinline__
float groupReduceSum(float val,unsigned int groupMask)
{
    #pragma unroll
    for(int stride = GROUP_SIZE / 2;stride > 0;stride /=2)
    {
        val += __shfl_down_sync(groupMask,val,stride,GROUP_SIZE);
    }
    return val;
}
// V6: Sub-warp Mapping + Register Caching
template<int VEC,int ITEMS_PER_THREAD,int GROUP_SIZE>
__global__ void softmaxV6Kernel(
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t M,
    int64_t N
)
{
    static_assert(VEC == 1 || VEC == 2);
    static_assert(ITEMS_PER_THREAD % VEC == 0);
    static_assert(
        GROUP_SIZE == 1  ||
        GROUP_SIZE == 2  ||
        GROUP_SIZE == 4  ||
        GROUP_SIZE == 8  ||
        GROUP_SIZE == 16 ||
        GROUP_SIZE == 32
    );

    constexpr int NUM_GROUPS = BLOCK_SIZE / GROUP_SIZE;
    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int groupId = tid / GROUP_SIZE;
    int groupLane = tid % GROUP_SIZE;
    int64_t row = static_cast<int64_t>(blockIdx.x) * NUM_GROUPS + groupId;
    if(row >= M)
    {
        return;
    }
    unsigned int groupMask =(FULL_MASK >> (WARP_SIZE - GROUP_SIZE)) << (lane - groupLane);
    const __half* XRow = X + row * N;
    __half* YRow = Y + row * N;
    float buf[ITEMS_PER_THREAD];
    // STEP 1: Load, cache and local max
    float localMax = -CUDART_INF_F;
    #pragma unroll
    for(int i = 0;i < ITEMS_PER_THREAD;i += VEC)
    {
        int64_t col = groupLane * VEC + i * GROUP_SIZE;
        if constexpr(VEC == 2)
        {
            float x0 = -CUDART_INF_F;
            float x1 = -CUDART_INF_F;
            if(col < N)
            {
                __half2 h  = *reinterpret_cast<const __half2*>(XRow + col);
                float2 x = __half22float2(h);
                x0 = x.x;
                x1 = x.y;
            }
            buf[i] = x0;
            buf[i + 1] = x1;
            localMax = fmaxf(localMax,fmaxf(x0,x1));
        }else{
            float x = -CUDART_INF_F;
            if(col < N)
            {
                x = __half2float(XRow[col]);
            }
            buf[i] = x;
            localMax = fmaxf(localMax, x);
        }
    }
    // STEP 2: Group max reduction and broadcast
    float rowMax = localMax;
    if constexpr(GROUP_SIZE > 1)
    {
        localMax = groupReduceMax<GROUP_SIZE>(localMax,groupMask);
        rowMax = __shfl_sync(groupMask,localMax,0,GROUP_SIZE);
    }
    // STEP 3: Compute and cache exponential
    float localSum = 0.0f;
    #pragma unroll
    for(int i = 0;i < ITEMS_PER_THREAD; ++i)
    {
        float e = expf(buf[i] - rowMax);
        buf[i] = e;
        localSum += e;
    }
    // STEP 4: Group sum reduction and broadcast
    float rowSum = localSum;
    if constexpr(GROUP_SIZE > 1)
    {
        localSum = groupReduceSum<GROUP_SIZE>(localSum,groupMask);
        rowSum = __shfl_sync(groupMask,localSum,0,GROUP_SIZE);
    }
    float invSum = 1.0f / rowSum;
    // STEP 5: Normalize and store
    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; i += VEC)
    {
        int64_t col = groupLane * VEC + i * GROUP_SIZE;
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
// Launch selected kernel
template<int VEC, int ITEMS_PER_THREAD, int GROUP_SIZE>
static void launchSoftmaxV6(
    const __half* X,
    __half* Y,
    int64_t M,
    int64_t N,
    cudaStream_t stream
)
{
    constexpr int NUM_GROUPS =
        BLOCK_SIZE / GROUP_SIZE;

    int64_t gridSize =
        (M - 1) / NUM_GROUPS + 1;

    TORCH_CHECK(
        gridSize <= std::numeric_limits<int>::max(),
        "Grid size is too large"
    );

    dim3 block(BLOCK_SIZE);
    dim3 grid(static_cast<unsigned int>(gridSize));

    softmaxV6Kernel<VEC, ITEMS_PER_THREAD, GROUP_SIZE>
        <<<grid, block, 0, stream>>>(
            X, Y, M, N
        );
}


// Dispatch GROUP_SIZE and ITEMS_PER_THREAD
template<int VEC>
static void dispatchSoftmaxV6(
    const __half* X,
    __half* Y,
    int64_t M,
    int64_t N,
    cudaStream_t stream
)
{
    if(N <= 8)
    {
        launchSoftmaxV6<VEC, 8, 1>(
            X, Y, M, N, stream
        );
    }
    else if(N <= 16)
    {
        launchSoftmaxV6<VEC, 8, 2>(
            X, Y, M, N, stream
        );
    }
    else if(N <= 32)
    {
        launchSoftmaxV6<VEC, 8, 4>(
            X, Y, M, N, stream
        );
    }
    else if(N <= 64)
    {
        launchSoftmaxV6<VEC, 8, 8>(
            X, Y, M, N, stream
        );
    }
    else if(N <= 128)
    {
        launchSoftmaxV6<VEC, 8, 16>(
            X, Y, M, N, stream
        );
    }
    else if(N <= 256)
    {
        launchSoftmaxV6<VEC, 8, 32>(
            X, Y, M, N, stream
        );
    }
    else if(N <= 512)
    {
        launchSoftmaxV6<VEC, 16, 32>(
            X, Y, M, N, stream
        );
    }
    else
    {
        launchSoftmaxV6<VEC, 32, 32>(
            X, Y, M, N, stream
        );
    }
}


// Launcher
at::Tensor softmaxV6(at::Tensor X)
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


    // STEP 6: Get current CUDA stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();


    // STEP 7: Get pointers
    const __half* XPtr =
        reinterpret_cast<const __half*>(
            X.data_ptr<at::Half>()
        );

    __half* YPtr =
        reinterpret_cast<__half*>(
            Y.data_ptr<at::Half>()
        );


    // STEP 8: Check alignment
    bool isAligned =
        N % 2 == 0 &&
        reinterpret_cast<uintptr_t>(XPtr) % 4 == 0 &&
        reinterpret_cast<uintptr_t>(YPtr) % 4 == 0;


    // STEP 9: Dispatch kernel
    if(isAligned)
    {
        dispatchSoftmaxV6<2>(
            XPtr,
            YPtr,
            M,
            N,
            stream
        );
    }
    else
    {
        dispatchSoftmaxV6<1>(
            XPtr,
            YPtr,
            M,
            N,
            stream
        );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}