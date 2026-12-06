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

#if TUNE_ROWS_PER_GROUP == 1
template<int BLOCK_SIZE, int VEC,
         int GROUP_SIZE, int ITEMS_PER_THREAD>
__global__ void softmaxTuneGroupKernel(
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
        float e = expf(buf[i] - rowMax);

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

    float invSum = 1.0f / rowSum;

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

#else

template<int BLOCK_SIZE, int VEC,
         int GROUP_SIZE, int ITEMS_PER_THREAD>
__global__ void softmaxTuneGroupKernel(
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t M,
    int64_t N
)
{
    constexpr int ROWS_PER_GROUP = 2;

    constexpr int NUM_GROUPS =
        BLOCK_SIZE / GROUP_SIZE;

    constexpr int ROWS_PER_BLOCK =
        NUM_GROUPS * ROWS_PER_GROUP;

    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;

    int groupId = tid / GROUP_SIZE;
    int groupLane = tid % GROUP_SIZE;

    int64_t row0 =
        static_cast<int64_t>(blockIdx.x)
        * ROWS_PER_BLOCK
        + groupId * ROWS_PER_GROUP;

    if(row0 >= M)
        return;

    bool valid[ROWS_PER_GROUP] = {
        true,
        row0 + 1 < M
    };

    unsigned int groupMask =
        (FULL_MASK >> (WARP_SIZE - GROUP_SIZE))
        << (lane - groupLane);

    float buf[ROWS_PER_GROUP][ITEMS_PER_THREAD];

    float localMax[ROWS_PER_GROUP] = {
        -CUDART_INF_F,
        -CUDART_INF_F
    };


    // STEP 1: Load, cache and local max
    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; i += VEC)
    {
        int64_t col =
            groupLane * VEC + i * GROUP_SIZE;

        #pragma unroll
        for(int r = 0; r < ROWS_PER_GROUP; ++r)
        {
            float x[VEC];

            #pragma unroll
            for(int k = 0; k < VEC; ++k)
            {
                x[k] = -CUDART_INF_F;
            }

            if(valid[r] && col < N)
            {
                const __half* XRow =
                    X + (row0 + r) * N;

                loadPack<VEC>(XRow + col, x);
            }

            #pragma unroll
            for(int k = 0; k < VEC; ++k)
            {
                buf[r][i + k] = x[k];

                localMax[r] = fmaxf(
                    localMax[r], x[k]
                );
            }
        }
    }


    // STEP 2: Interleaved group max reduction
    #pragma unroll
    for(int stride = GROUP_SIZE / 2;
        stride > 0;
        stride /= 2)
    {
        #pragma unroll
        for(int r = 0; r < ROWS_PER_GROUP; ++r)
        {
            float other = __shfl_down_sync(
                groupMask,
                localMax[r],
                stride,
                GROUP_SIZE
            );

            localMax[r] = fmaxf(
                localMax[r], other
            );
        }
    }

    float rowMax[ROWS_PER_GROUP];

    #pragma unroll
    for(int r = 0; r < ROWS_PER_GROUP; ++r)
    {
        rowMax[r] = __shfl_sync(
            groupMask,
            localMax[r],
            0,
            GROUP_SIZE
        );
    }


    // STEP 3: Compute and cache exponential
    float localSum[ROWS_PER_GROUP] = {
        0.0f,
        0.0f
    };

    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; ++i)
    {
        #pragma unroll
        for(int r = 0; r < ROWS_PER_GROUP; ++r)
        {
            float e = valid[r]
                ? expf(buf[r][i] - rowMax[r])
                : 0.0f;

            buf[r][i] = e;

            localSum[r] += e;
        }
    }


    // STEP 4: Interleaved group sum reduction
    #pragma unroll
    for(int stride = GROUP_SIZE / 2;
        stride > 0;
        stride /= 2)
    {
        #pragma unroll
        for(int r = 0; r < ROWS_PER_GROUP; ++r)
        {
            localSum[r] += __shfl_down_sync(
                groupMask,
                localSum[r],
                stride,
                GROUP_SIZE
            );
        }
    }

    float invSum[ROWS_PER_GROUP];

    #pragma unroll
    for(int r = 0; r < ROWS_PER_GROUP; ++r)
    {
        float rowSum = __shfl_sync(
            groupMask,
            localSum[r],
            0,
            GROUP_SIZE
        );

        invSum[r] = valid[r]
            ? 1.0f / rowSum
            : 0.0f;
    }


    // STEP 5: Normalize and store
    #pragma unroll
    for(int i = 0; i < ITEMS_PER_THREAD; i += VEC)
    {
        int64_t col =
            groupLane * VEC + i * GROUP_SIZE;

        #pragma unroll
        for(int r = 0; r < ROWS_PER_GROUP; ++r)
        {
            if(valid[r] && col < N)
            {
                float y[VEC];

                #pragma unroll
                for(int k = 0; k < VEC; ++k)
                {
                    y[k] =
                        buf[r][i + k] * invSum[r];
                }

                __half* YRow =
                    Y + (row0 + r) * N;

                storePack<VEC>(YRow + col, y);
            }
        }
    }
}

#endif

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
        int64_t gridSize =
            (M - 1) /
            (NUM_GROUPS * TUNE_ROWS_PER_GROUP) + 1;

        TORCH_CHECK(
            gridSize <= std::numeric_limits<int>::max(),
            "Grid size is too large"
        );

        softmaxTuneGroupKernel<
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

// Dispatch GROUP_SIZE
template<int BLOCK_SIZE, int VEC>
static void dispatchGroup(
    const __half* X,
    __half* Y,
    int64_t M,
    int64_t N,
    int64_t groupSize,
    cudaStream_t stream
)
{
    #define LAUNCH_GROUP(G) \
        launchGroup<BLOCK_SIZE, VEC, G>(X, Y, M, N, stream)

    switch(groupSize)
    {
        case 1:
            LAUNCH_GROUP(1);
            break;
        case 2:
            LAUNCH_GROUP(2);
            break;
        case 4:
            LAUNCH_GROUP(4);
            break;
        case 8:
            LAUNCH_GROUP(8);
            break;
        case 16:
            LAUNCH_GROUP(16);
            break;
        case 32:
            LAUNCH_GROUP(32);
            break;
        default:
            TORCH_CHECK(false, "Unsupported GROUP_SIZE");
    }

    #undef LAUNCH_GROUP
}

// Launcher
at::Tensor TUNE_ENTRY(
    at::Tensor X,
    int64_t vec,
    int64_t groupSize
)
{
    TORCH_CHECK(X.is_cuda(), "X must be CUDA");
    TORCH_CHECK(X.scalar_type() == at::kHalf, "FP16 only");
    TORCH_CHECK(X.dim() == 2, "Expected [M, N]");
    TORCH_CHECK(X.is_contiguous(), "X must be contiguous");

    TORCH_CHECK(
        vec == 1 || vec == 2 || vec == 4 || vec == 8,
        "Unsupported VEC"
    );

    TORCH_CHECK(
        groupSize == 1  || groupSize == 2 ||
        groupSize == 4  || groupSize == 8 ||
        groupSize == 16 || groupSize == 32,
        "Unsupported GROUP_SIZE"
    );

    int64_t M = X.size(0);
    int64_t N = X.size(1);

    TORCH_CHECK(N <= 1024, "N must be <= 1024");
    TORCH_CHECK(N <= groupSize * 64, "Cache capacity exceeded");

    const c10::cuda::CUDAGuard guard(X.device());

    auto Y = at::empty_like(X);

    if(M == 0 || N == 0)
        return Y;

    const __half* XPtr =
        reinterpret_cast<const __half*>(
            X.data_ptr<at::Half>()
        );

    __half* YPtr =
        reinterpret_cast<__half*>(
            Y.data_ptr<at::Half>()
        );

    TORCH_CHECK(
        N % vec == 0 &&
        reinterpret_cast<uintptr_t>(XPtr) % (vec * 2) == 0 &&
        reinterpret_cast<uintptr_t>(YPtr) % (vec * 2) == 0,
        "Invalid vector alignment"
    );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    #define DISPATCH_VEC(V) \
        dispatchGroup<TUNE_BLOCK_SIZE, V>( \
            XPtr, YPtr, M, N, groupSize, stream \
        )

    switch(vec)
    {
        case 1:
            DISPATCH_VEC(1);
            break;
        case 2:
            DISPATCH_VEC(2);
            break;
        case 4:
            DISPATCH_VEC(4);
            break;
        case 8:
            DISPATCH_VEC(8);
            break;
    }

    #undef DISPATCH_VEC

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}
