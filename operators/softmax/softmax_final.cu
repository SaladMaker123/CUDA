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


#include <limits>

template<int GROUP_SIZE, bool IS_MAX>
static __device__ __forceinline__
float groupReduce(float val, unsigned int groupMask)
{
    #pragma unroll
    for(int stride = GROUP_SIZE / 2;
        stride > 0;
        stride /= 2)
    {
        float other = __shfl_down_sync(
            groupMask, val, stride, GROUP_SIZE
        );

        if constexpr(IS_MAX)
            val = fmaxf(val, other);
        else
            val += other;
    }

    return val;
}

template<int BLOCK_SIZE, int VEC,
         int GROUP_SIZE, int ITEMS_PER_THREAD>
__global__ void softmaxFinalGroupKernel(
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t M,
    int64_t N
)
{
    static_assert(ITEMS_PER_THREAD % VEC == 0);

    constexpr int NUM_GROUPS = BLOCK_SIZE / GROUP_SIZE;

    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;

    int groupId = tid / GROUP_SIZE;
    int groupLane = tid % GROUP_SIZE;

    int64_t row =
        static_cast<int64_t>(blockIdx.x) * NUM_GROUPS
        + groupId;

    if(row >= M)
        return;

    unsigned int groupMask =
        (FULL_MASK >> (WARP_SIZE - GROUP_SIZE))
        << (lane - groupLane);

    const __half* XRow = X + row * N;
    __half* YRow = Y + row * N;

    float buf[ITEMS_PER_THREAD];

    // STEP 1: Load, cache and local max
    float localMax = -CUDART_INF_F;

    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; i += VEC)
    {
        int64_t col = groupLane * VEC + i * GROUP_SIZE;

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

    // STEP 2: Group max reduction and broadcast
    float rowMax = localMax;

    if constexpr(GROUP_SIZE > 1)
    {
        localMax = groupReduce<GROUP_SIZE, true>(
            localMax, groupMask
        );

        rowMax = __shfl_sync(
            groupMask, localMax, 0, GROUP_SIZE
        );
    }

    // STEP 3: Compute and cache exponential
    float localSum = 0.0f;

    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; ++i)
    {
        float e = __expf(buf[i] - rowMax);

        buf[i] = e;
        localSum += e;
    }

    // STEP 4: Group sum reduction and broadcast
    float rowSum = localSum;

    if constexpr(GROUP_SIZE > 1)
    {
        localSum = groupReduce<GROUP_SIZE, false>(
            localSum, groupMask
        );

        rowSum = __shfl_sync(
            groupMask, localSum, 0, GROUP_SIZE
        );
    }

    float invSum = __fdividef(1.0f, rowSum);

    // STEP 5: Normalize and store
    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; i += VEC)
    {
        int64_t col = groupLane * VEC + i * GROUP_SIZE;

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

// Dispatch register cache capacity
template<int BLOCK_SIZE, int VEC,
         int GROUP_SIZE, int ITEMS = VEC>
static void launchGroup(
    const __half* X,
    __half* Y,
    int64_t M,
    int64_t N,
    cudaStream_t stream
)
{
    constexpr int NUM_GROUPS = BLOCK_SIZE / GROUP_SIZE;

    if(N <= GROUP_SIZE * ITEMS)
    {
        int64_t gridSize = (M - 1) / NUM_GROUPS + 1;

        TORCH_CHECK(
            gridSize <= std::numeric_limits<int>::max(),
            "Grid size is too large"
        );

        softmaxFinalGroupKernel<
            BLOCK_SIZE, VEC, GROUP_SIZE, ITEMS
        ><<<gridSize, BLOCK_SIZE, 0, stream>>>(
            X, Y, M, N
        );

        return;
    }

    if constexpr(ITEMS < 64 && ITEMS * GROUP_SIZE < 1024)
    {
        launchGroup<
            BLOCK_SIZE, VEC, GROUP_SIZE, ITEMS * 2
        >(X, Y, M, N, stream);
    }
    else
    {
        TORCH_CHECK(false, "Register cache capacity exceeded");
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
__global__ void softmaxFinalBlockKernel(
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
            localSum += __expf(x[k] - rowMax);
        }
    }

    float rowSum =
        blockReduce<BLOCK_SIZE, false>(localSum, sSum);

    float invSum = __fdividef(1.0f, rowSum);

    for(int64_t col = tid * VEC;
        col < N;
        col += BLOCK_SIZE * VEC)
    {
        float x[VEC];

        loadPack<VEC>(XRow + col, x);

        #pragma unroll
        for(int k = 0; k < VEC; ++k)
        {
            x[k] = __expf(x[k] - rowMax) * invSum;
        }

        storePack<VEC>(YRow + col, x);
    }
}



// Check vector alignment
static bool canVectorize(
    const __half* X,
    const __half* Y,
    int64_t N,
    int vec
)
{
    return N % vec == 0 &&
        reinterpret_cast<uintptr_t>(X) % (vec * 2) == 0 &&
        reinterpret_cast<uintptr_t>(Y) % (vec * 2) == 0;
}


// Select valid vector width
static int selectVec(
    const __half* X,
    const __half* Y,
    int64_t N,
    int preferredVec
)
{
    for(int vec = preferredVec; vec >= 1; vec /= 2)
    {
        if(canVectorize(X, Y, N, vec))
        {
            return vec;
        }
    }

    return 1;
}


// Group kernel vector dispatch
template<int BLOCK_SIZE, int GROUP_SIZE>
static void launchFinalGroup(
    const __half* X,
    __half* Y,
    int64_t M,
    int64_t N,
    int preferredVec,
    cudaStream_t stream
)
{
    int vec = selectVec(
        X, Y, N, preferredVec
    );

    switch(vec)
    {
        case 8:
            launchGroup<BLOCK_SIZE, 8, GROUP_SIZE>(
                X, Y, M, N, stream
            );
            break;

        case 4:
            launchGroup<BLOCK_SIZE, 4, GROUP_SIZE>(
                X, Y, M, N, stream
            );
            break;

        case 2:
            launchGroup<BLOCK_SIZE, 2, GROUP_SIZE>(
                X, Y, M, N, stream
            );
            break;

        default:
            launchGroup<BLOCK_SIZE, 1, GROUP_SIZE>(
                X, Y, M, N, stream
            );
            break;
    }
}


// Block kernel vector dispatch
template<int BLOCK_SIZE>
static void launchFinalBlock(
    const __half* X,
    __half* Y,
    int64_t M,
    int64_t N,
    int preferredVec,
    cudaStream_t stream
)
{
    TORCH_CHECK(
        M <= std::numeric_limits<int>::max(),
        "Grid size is too large"
    );

    int vec = selectVec(
        X, Y, N, preferredVec
    );

    dim3 grid(static_cast<unsigned int>(M));
    dim3 block(BLOCK_SIZE);

    switch(vec)
    {
        case 8:
            softmaxFinalBlockKernel<BLOCK_SIZE, 8>
                <<<grid, block, 0, stream>>>(
                    X, Y, M, N
                );
            break;

        case 4:
            softmaxFinalBlockKernel<BLOCK_SIZE, 4>
                <<<grid, block, 0, stream>>>(
                    X, Y, M, N
                );
            break;

        case 2:
            softmaxFinalBlockKernel<BLOCK_SIZE, 2>
                <<<grid, block, 0, stream>>>(
                    X, Y, M, N
                );
            break;

        default:
            softmaxFinalBlockKernel<BLOCK_SIZE, 1>
                <<<grid, block, 0, stream>>>(
                    X, Y, M, N
                );
            break;
    }
}


// Shape-aware dispatch
static void dispatchSoftmaxFinal(
    const __half* X,
    __half* Y,
    int64_t M,
    int64_t N,
    cudaStream_t stream
)
{
    // Short rows
    if(N <= 64)
    {
        if(M <= 32)
        {
            launchFinalGroup<64, 16>(
                X, Y, M, N, 1, stream
            );
        }
        else
        {
            launchFinalGroup<128, 16>(
                X, Y, M, N, 1, stream
            );
        }
    }

    // Medium-short rows
    else if(N <= 128)
    {
        if(M <= 128)
        {
            launchFinalGroup<64, 32>(
                X, Y, M, N, 2, stream
            );
        }
        else if(M < 8192)
        {
            if(canVectorize(X, Y, N, 2))
            {
                launchFinalGroup<32, 16>(
                    X, Y, M, N, 2, stream
                );
            }
            else
            {
                launchFinalGroup<128, 32>(
                    X, Y, M, N, 1, stream
                );
            }
        }
        else
        {
            if(canVectorize(X, Y, N, 8))
            {
                launchFinalGroup<256, 8>(
                    X, Y, M, N, 8, stream
                );
            }
            else if(canVectorize(X, Y, N, 4))
            {
                launchFinalGroup<128, 8>(
                    X, Y, M, N, 4, stream
                );
            }
            else
            {
                launchFinalGroup<64, 16>(
                    X, Y, M, N, 2, stream
                );
            }
        }
    }

    // Medium rows
    else if(N <= 512)
    {
        if(M <= 128)
        {
            launchFinalGroup<32, 32>(
                X, Y, M, N, 2, stream
            );
        }
        else
        {
            launchFinalGroup<128, 32>(
                X, Y, M, N, 4, stream
            );
        }
    }

    // Register-cached long rows
    else if(N <= 1024)
    {
        if(M <= 128)
        {
            launchFinalGroup<64, 32>(
                X, Y, M, N, 1, stream
            );
        }
        else
        {
            launchFinalGroup<32, 32>(
                X, Y, M, N, 8, stream
            );
        }
    }

    // Block reduction
    else if(N <= 4096)
    {
        if(M <= 128)
        {
            launchFinalBlock<256>(
                X, Y, M, N, 2, stream
            );
        }
        else
        {
            launchFinalBlock<512>(
                X, Y, M, N, 1, stream
            );
        }
    }

    // Very long rows
    else
    {
        launchFinalBlock<512>(
            X, Y, M, N, 8, stream
        );
    }
}


// Final launcher
at::Tensor softmaxFinal(at::Tensor X)
{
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

    const c10::cuda::CUDAGuard deviceGuard(
        X.device()
    );

    auto Y = at::empty_like(X);

    if(M == 0 || N == 0)
    {
        return Y;
    }

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    const __half* XPtr =
        reinterpret_cast<const __half*>(
            X.data_ptr<at::Half>()
        );

    __half* YPtr =
        reinterpret_cast<__half*>(
            Y.data_ptr<at::Half>()
        );

    dispatchSoftmaxFinal(
        XPtr,
        YPtr,
        M,
        N,
        stream
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}
