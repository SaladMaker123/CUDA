#include <ATen/ATen.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

constexpr int WARP_SIZE = 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;

static __device__ __forceinline__
void unpack2(unsigned int bits, float& x0, float& x1)
{
    x0 = __half2float(
        __ushort_as_half(static_cast<unsigned short>(bits))
    );

    x1 = __half2float(
        __ushort_as_half(static_cast<unsigned short>(bits >> 16))
    );
}

static __device__ __forceinline__
unsigned int pack2(float x0, float x1)
{
    unsigned int lo = __half_as_ushort(__float2half_rn(x0));
    unsigned int hi = __half_as_ushort(__float2half_rn(x1));

    return lo | (hi << 16);
}

// Vectorized load
template<int VEC>
static __device__ __forceinline__
void loadPack(const __half* ptr, float (&x)[VEC])
{
    if constexpr(VEC == 1)
    {
        x[0] = __half2float(ptr[0]);
    }
    else if constexpr(VEC == 2)
    {
        __half2 h = *reinterpret_cast<const __half2*>(ptr);
        float2 f = __half22float2(h);

        x[0] = f.x;
        x[1] = f.y;
    }
    else if constexpr(VEC == 4)
    {
        uint2 h = *reinterpret_cast<const uint2*>(ptr);

        unpack2(h.x, x[0], x[1]);
        unpack2(h.y, x[2], x[3]);
    }
    else if constexpr(VEC == 8)
    {
        uint4 h = *reinterpret_cast<const uint4*>(ptr);

        unpack2(h.x, x[0], x[1]);
        unpack2(h.y, x[2], x[3]);
        unpack2(h.z, x[4], x[5]);
        unpack2(h.w, x[6], x[7]);
    }
}

// Vectorized store
template<int VEC>
static __device__ __forceinline__
void storePack(__half* ptr, const float (&x)[VEC])
{
    if constexpr(VEC == 1)
    {
        ptr[0] = __float2half_rn(x[0]);
    }
    else if constexpr(VEC == 2)
    {
        *reinterpret_cast<__half2*>(ptr) =
            __floats2half2_rn(x[0], x[1]);
    }
    else if constexpr(VEC == 4)
    {
        uint2 h;

        h.x = pack2(x[0], x[1]);
        h.y = pack2(x[2], x[3]);

        *reinterpret_cast<uint2*>(ptr) = h;
    }
    else if constexpr(VEC == 8)
    {
        uint4 h;

        h.x = pack2(x[0], x[1]);
        h.y = pack2(x[2], x[3]);
        h.z = pack2(x[4], x[5]);
        h.w = pack2(x[6], x[7]);

        *reinterpret_cast<uint4*>(ptr) = h;
    }
}

template<bool IS_MAX>
static __device__ __forceinline__
float combine(float a, float b)
{
    if constexpr(IS_MAX)
        return fmaxf(a, b);
    else
        return a + b;
}

template<bool IS_MAX>
static __device__ __forceinline__
float warpReduce(float val)
{
    #pragma unroll
    for(int stride = WARP_SIZE / 2;
        stride > 0;
        stride /= 2)
    {
        val = combine<IS_MAX>(
            val,
            __shfl_down_sync(FULL_MASK, val, stride)
        );
    }

    return val;
}

template<int BLOCK_SIZE, bool IS_MAX>
static __device__ __forceinline__
float blockReduce(float val, float* sReduce)
{
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    int lane = threadIdx.x % WARP_SIZE;
    int warpId = threadIdx.x / WARP_SIZE;

    val = warpReduce<IS_MAX>(val);

    if(lane == 0)
    {
        sReduce[warpId] = val;
    }

    __syncthreads();

    if(warpId == 0)
    {
        val = lane < NUM_WARPS
            ? sReduce[lane]
            : (IS_MAX ? -CUDART_INF_F : 0.0f);

        val = warpReduce<IS_MAX>(val);

        if(lane == 0)
        {
            sReduce[0] = val;
        }
    }

    __syncthreads();

    return sReduce[0];
}

// V2-style block reduction
template<int BLOCK_SIZE, int VEC>
__global__ void softmaxTuneBlockKernel(
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t M,
    int64_t N
)
{
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    __shared__ float sMax[NUM_WARPS];
    __shared__ float sSum[NUM_WARPS];

    int tid = threadIdx.x;
    int64_t row = blockIdx.x;

    const __half* XRow = X + row * N;
    __half* YRow = Y + row * N;

    float localMax = -CUDART_INF_F;

    for(int64_t col = tid * VEC;
        col < N;
        col += BLOCK_SIZE * VEC)
    {
        float x[VEC];

        loadPack<VEC>(XRow + col, x);

        #pragma unroll
        for(int k = 0; k < VEC; ++k)
        {
            localMax = fmaxf(localMax, x[k]);
        }
    }

    float rowMax =
        blockReduce<BLOCK_SIZE, true>(localMax, sMax);

    float localSum = 0.0f;

    for(int64_t col = tid * VEC;
        col < N;
        col += BLOCK_SIZE * VEC)
    {
        float x[VEC];

        loadPack<VEC>(XRow + col, x);

        #pragma unroll
        for(int k = 0; k < VEC; ++k)
        {
            localSum += expf(x[k] - rowMax);
        }
    }

    float rowSum =
        blockReduce<BLOCK_SIZE, false>(localSum, sSum);

    float invSum = 1.0f / rowSum;

    for(int64_t col = tid * VEC;
        col < N;
        col += BLOCK_SIZE * VEC)
    {
        float x[VEC];

        loadPack<VEC>(XRow + col, x);

        #pragma unroll
        for(int k = 0; k < VEC; ++k)
        {
            x[k] = expf(x[k] - rowMax) * invSum;
        }

        storePack<VEC>(YRow + col, x);
    }
}

// V5-style register caching
template<int BLOCK_SIZE, int VEC, int ITEMS_PER_THREAD>
__global__ void softmaxTuneWarpKernel(
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t M,
    int64_t N
)
{
    static_assert(ITEMS_PER_THREAD % VEC == 0);

    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    int lane = threadIdx.x % WARP_SIZE;
    int warpId = threadIdx.x / WARP_SIZE;

    int64_t row =
        static_cast<int64_t>(blockIdx.x) * NUM_WARPS
        + warpId;

    if(row >= M)
        return;

    const __half* XRow = X + row * N;
    __half* YRow = Y + row * N;

    float buf[ITEMS_PER_THREAD];

    float localMax = -CUDART_INF_F;

    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; i += VEC)
    {
        int64_t col = lane * VEC + i * WARP_SIZE;

        float x[VEC];

        #pragma unroll
        for(int k = 0; k < VEC; ++k)
        {
            x[k] = -CUDART_INF_F;
        }

        if(col < N)
        {
            loadPack<VEC>(XRow + col, x);
        }

        #pragma unroll
        for(int k = 0; k < VEC; ++k)
        {
            buf[i + k] = x[k];
            localMax = fmaxf(localMax, x[k]);
        }
    }

    localMax = warpReduce<true>(localMax);

    float rowMax =
        __shfl_sync(FULL_MASK, localMax, 0);

    float localSum = 0.0f;

    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; ++i)
    {
        float e = expf(buf[i] - rowMax);

        buf[i] = e;
        localSum += e;
    }

    localSum = warpReduce<false>(localSum);

    float rowSum =
        __shfl_sync(FULL_MASK, localSum, 0);

    float invSum = 1.0f / rowSum;

    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; i += VEC)
    {
        int64_t col = lane * VEC + i * WARP_SIZE;

        if(col < N)
        {
            float y[VEC];

            #pragma unroll
            for(int k = 0; k < VEC; ++k)
            {
                y[k] = buf[i + k] * invSum;
            }

            storePack<VEC>(YRow + col, y);
        }
    }
}

template<int BLOCK_SIZE, int VEC>
static void launchTune(
    const __half* X,
    __half* Y,
    int64_t M,
    int64_t N,
    cudaStream_t stream
)
{
    if(N > 1024)
    {
        softmaxTuneBlockKernel<BLOCK_SIZE, VEC>
            <<<M, BLOCK_SIZE, 0, stream>>>(X, Y, M, N);

        return;
    }

    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    int64_t gridSize = (M - 1) / NUM_WARPS + 1;

    #define LAUNCH_WARP(ITEMS)                           \
        softmaxTuneWarpKernel<BLOCK_SIZE, VEC, ITEMS>    \
            <<<gridSize, BLOCK_SIZE, 0, stream>>>(X, Y, M, N)

    if constexpr(VEC <= 1)
    {
        if(N <= 32)
        {
            LAUNCH_WARP(1);
            return;
        }
    }

    if constexpr(VEC <= 2)
    {
        if(N <= 64)
        {
            LAUNCH_WARP(2);
            return;
        }
    }

    if constexpr(VEC <= 4)
    {
        if(N <= 128)
        {
            LAUNCH_WARP(4);
            return;
        }
    }

    if(N <= 256)
    {
        LAUNCH_WARP(8);
    }
    else if(N <= 512)
    {
        LAUNCH_WARP(16);
    }
    else
    {
        LAUNCH_WARP(32);
    }

    #undef LAUNCH_WARP
}

template<int BLOCK_SIZE>
static void dispatchVec(
    const __half* X,
    __half* Y,
    int64_t M,
    int64_t N,
    int64_t vec,
    cudaStream_t stream
)
{
    switch(vec)
    {
        case 1:
            launchTune<BLOCK_SIZE, 1>(X, Y, M, N, stream);
            break;

        case 2:
            launchTune<BLOCK_SIZE, 2>(X, Y, M, N, stream);
            break;

        case 4:
            launchTune<BLOCK_SIZE, 4>(X, Y, M, N, stream);
            break;

        case 8:
            launchTune<BLOCK_SIZE, 8>(X, Y, M, N, stream);
            break;

        default:
            TORCH_CHECK(false, "Unsupported VEC");
    }
}

at::Tensor softmaxTune(
    at::Tensor X,
    int64_t blockSize,
    int64_t vec
)
{
    TORCH_CHECK(X.is_cuda(), "X must be CUDA");
    TORCH_CHECK(X.scalar_type() == at::kHalf, "FP16 only");
    TORCH_CHECK(X.dim() == 2, "Expected [M, N]");
    TORCH_CHECK(X.is_contiguous(), "X must be contiguous");

    TORCH_CHECK(
        vec == 1 || vec == 2 || vec == 4 || vec == 8,
        "Invalid VEC"
    );

    int64_t M = X.size(0);
    int64_t N = X.size(1);

    const c10::cuda::CUDAGuard guard(X.device());

    auto Y = at::empty_like(X);

    if(M == 0 || N == 0)
        return Y;

    const __half* XPtr =
        reinterpret_cast<const __half*>(X.data_ptr<at::Half>());

    __half* YPtr =
        reinterpret_cast<__half*>(Y.data_ptr<at::Half>());

    TORCH_CHECK(
        N % vec == 0 &&
        reinterpret_cast<uintptr_t>(XPtr) % (vec * 2) == 0 &&
        reinterpret_cast<uintptr_t>(YPtr) % (vec * 2) == 0,
        "Invalid vector alignment"
    );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    #define DISPATCH_BLOCK(B) \
        dispatchVec<B>(XPtr, YPtr, M, N, vec, stream)

    switch(blockSize)
    {
        case 32:
            DISPATCH_BLOCK(32);
            break;

        case 64:
            DISPATCH_BLOCK(64);
            break;

        case 128:
            DISPATCH_BLOCK(128);
            break;

        case 256:
            DISPATCH_BLOCK(256);
            break;

        case 512:
            DISPATCH_BLOCK(512);
            break;

        default:
            TORCH_CHECK(false, "Unsupported BLOCK_SIZE");
    }

    #undef DISPATCH_BLOCK

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}
