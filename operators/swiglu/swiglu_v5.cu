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
#include <utility>

// Address alignment check
static bool isAligned(const void* ptr, size_t alignment)
{
    return reinterpret_cast<uintptr_t>(ptr) % alignment == 0;
}

// Calculate grid size
template<int BLOCK_SIZE>
static int getGridSize(int64_t numElements)
{
    int64_t numBlocks =
        numElements / BLOCK_SIZE
        + (numElements % BLOCK_SIZE != 0);

    TORCH_CHECK(
        numBlocks <= std::numeric_limits<int>::max(),
        "Grid size is too large"
    );

    return static_cast<int>(numBlocks);
}

// Unpack uint32 to half2
static __device__ __forceinline__
__half2 unpackHalf2(unsigned int value)
{
    __half low = __ushort_as_half(
        static_cast<unsigned short>(value)
    );

    __half high = __ushort_as_half(
        static_cast<unsigned short>(value >> 16)
    );

    return __halves2half2(low, high);
}

// Pack half2 to uint32
static __device__ __forceinline__
unsigned int packHalf2(__half2 value)
{
    unsigned int low = __half_as_ushort(
        __low2half(value)
    );

    unsigned int high = __half_as_ushort(
        __high2half(value)
    );

    return low | (high << 16);
}

// SwiGLU computation for half2
static __device__ __forceinline__
__half2 computeHalf2(__half2 gate, __half2 up)
{
    float2 g = __half22float2(gate);
    float2 u = __half22float2(up);

    float sx = g.x / (1.0f + expf(-g.x));
    float sy = g.y / (1.0f + expf(-g.y));

    __half2 activated = __floats2half2_rn(sx, sy);

    float2 a = __half22float2(activated);

    return __floats2half2_rn(
        a.x * u.x,
        a.y * u.y
    );
}

// SwiGLU computation for packed half2
static __device__ __forceinline__
unsigned int computePackedHalf2(
    unsigned int gate,
    unsigned int up
)
{
    __half2 g = unpackHalf2(gate);
    __half2 u = unpackHalf2(up);

    __half2 y = computeHalf2(g, u);

    return packHalf2(y);
}

// SwiGLU V5: Scalar
template<typename T, int BLOCK_SIZE>
__global__ void swigluV5ScalarKernel(
    const T* G,
    const T* U,
    T* Y,
    int64_t numElements
)
{
    int64_t idx =
        static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE
        + threadIdx.x;

    if(idx >= numElements)
    {
        return;
    }

    float g = static_cast<float>(G[idx]);
    float u = static_cast<float>(U[idx]);

    float silu = g / (1.0f + expf(-g));

    T activated = static_cast<T>(silu);

    Y[idx] = static_cast<T>(
        static_cast<float>(activated) * u
    );
}

// SwiGLU V5: FP16 half2
template<int BLOCK_SIZE>
__global__ void swigluV5Half2Kernel(
    const __half2* G,
    const __half2* U,
    __half2* Y,
    int64_t numVecs
)
{
    int64_t idx =
        static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE
        + threadIdx.x;

    if(idx >= numVecs)
    {
        return;
    }

    Y[idx] = computeHalf2(G[idx], U[idx]);
}

// SwiGLU V5: FP16 uint4
template<int BLOCK_SIZE>
__global__ void swigluV5Uint4Kernel(
    const uint4* G,
    const uint4* U,
    uint4* Y,
    int64_t numVecs
)
{
    int64_t idx =
        static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE
        + threadIdx.x;

    if(idx >= numVecs)
    {
        return;
    }

    uint4 g = G[idx];
    uint4 u = U[idx];

    uint4 y;

    y.x = computePackedHalf2(g.x, u.x);
    y.y = computePackedHalf2(g.y, u.y);
    y.z = computePackedHalf2(g.z, u.z);
    y.w = computePackedHalf2(g.w, u.w);

    Y[idx] = y;
}

// SwiGLU V5: FP32 float4
template<int BLOCK_SIZE>
__global__ void swigluV5Float4Kernel(
    const float4* G,
    const float4* U,
    float4* Y,
    int64_t numVecs
)
{
    int64_t idx =
        static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE
        + threadIdx.x;

    if(idx >= numVecs)
    {
        return;
    }

    float4 g = G[idx];
    float4 u = U[idx];

    float4 y;

    y.x = (g.x / (1.0f + expf(-g.x))) * u.x;
    y.y = (g.y / (1.0f + expf(-g.y))) * u.y;
    y.z = (g.z / (1.0f + expf(-g.z))) * u.z;
    y.w = (g.w / (1.0f + expf(-g.w))) * u.w;

    Y[idx] = y;
}

// Launch selected kernel
template<int BLOCK_SIZE>
static void launchSwiGLU(
    const at::Tensor& G,
    const at::Tensor& U,
    at::Tensor& Y,
    int64_t numElements,
    int64_t vectorWidth,
    cudaStream_t stream
)
{
    // FP16 execution paths
    if(G.scalar_type() == at::kHalf)
    {
        const c10::Half* g = G.data_ptr<c10::Half>();
        const c10::Half* u = U.data_ptr<c10::Half>();
        c10::Half* y = Y.data_ptr<c10::Half>();

        bool canUint4 =
            numElements % 8 == 0 &&
            isAligned(g, sizeof(uint4)) &&
            isAligned(u, sizeof(uint4)) &&
            isAligned(y, sizeof(uint4));

        bool canHalf2 =
            numElements % 2 == 0 &&
            isAligned(g, sizeof(__half2)) &&
            isAligned(u, sizeof(__half2)) &&
            isAligned(y, sizeof(__half2));

        if(vectorWidth == 0)
        {
            if(canUint4)
            {
                vectorWidth = 8;
            }
            else if(canHalf2)
            {
                vectorWidth = 2;
            }
            else
            {
                vectorWidth = 1;
            }
        }

        if(vectorWidth == 8)
        {
            TORCH_CHECK(canUint4, "Invalid uint4 alignment or size");

            int64_t numVecs = numElements / 8;
            int gridSize = getGridSize<BLOCK_SIZE>(numVecs);

            swigluV5Uint4Kernel<BLOCK_SIZE>
                <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const uint4*>(g),
                    reinterpret_cast<const uint4*>(u),
                    reinterpret_cast<uint4*>(y),
                    numVecs
                );
        }
        else if(vectorWidth == 2)
        {
            TORCH_CHECK(canHalf2, "Invalid half2 alignment or size");

            int64_t numVecs = numElements / 2;
            int gridSize = getGridSize<BLOCK_SIZE>(numVecs);

            swigluV5Half2Kernel<BLOCK_SIZE>
                <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const __half2*>(g),
                    reinterpret_cast<const __half2*>(u),
                    reinterpret_cast<__half2*>(y),
                    numVecs
                );
        }
        else
        {
            int gridSize =
                getGridSize<BLOCK_SIZE>(numElements);

            swigluV5ScalarKernel<c10::Half, BLOCK_SIZE>
                <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                    g, u, y, numElements
                );
        }
    }

    // FP32 execution paths
    else
    {
        const float* g = G.data_ptr<float>();
        const float* u = U.data_ptr<float>();
        float* y = Y.data_ptr<float>();

        bool canFloat4 =
            numElements % 4 == 0 &&
            isAligned(g, sizeof(float4)) &&
            isAligned(u, sizeof(float4)) &&
            isAligned(y, sizeof(float4));

        if(vectorWidth == 0)
        {
            vectorWidth = canFloat4 ? 4 : 1;
        }

        if(vectorWidth == 4)
        {
            TORCH_CHECK(canFloat4, "Invalid float4 alignment or size");

            int64_t numVecs = numElements / 4;
            int gridSize = getGridSize<BLOCK_SIZE>(numVecs);

            swigluV5Float4Kernel<BLOCK_SIZE>
                <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                    reinterpret_cast<const float4*>(g),
                    reinterpret_cast<const float4*>(u),
                    reinterpret_cast<float4*>(y),
                    numVecs
                );
        }
        else
        {
            int gridSize =
                getGridSize<BLOCK_SIZE>(numElements);

            swigluV5ScalarKernel<float, BLOCK_SIZE>
                <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                    g, u, y, numElements
                );
        }
    }
}

// CUDA Launcher
at::Tensor swigluV5(
    at::Tensor G,
    at::Tensor U,
    int64_t blockSize,
    int64_t vectorWidth
)
{
    // STEP 1: Check input tensors
    TORCH_CHECK(G.is_cuda(), "G must be a CUDA tensor");
    TORCH_CHECK(U.is_cuda(), "U must be a CUDA tensor");

    TORCH_CHECK(
        G.device() == U.device(),
        "G and U must be on the same device"
    );

    TORCH_CHECK(
        G.scalar_type() == at::kHalf ||
        G.scalar_type() == at::kFloat,
        "G must be FP16 or FP32"
    );

    TORCH_CHECK(
        G.scalar_type() == U.scalar_type(),
        "G and U must have the same dtype"
    );

    TORCH_CHECK(
        G.sizes() == U.sizes(),
        "G and U must have the same shape"
    );

    TORCH_CHECK(G.is_contiguous(), "G must be contiguous");
    TORCH_CHECK(U.is_contiguous(), "U must be contiguous");

    // STEP 2: Check tuning parameters
    TORCH_CHECK(
        blockSize == 64 ||
        blockSize == 128 ||
        blockSize == 256 ||
        blockSize == 512,
        "Invalid block size"
    );

    if(G.scalar_type() == at::kHalf)
    {
        TORCH_CHECK(
            vectorWidth == 0 ||
            vectorWidth == 1 ||
            vectorWidth == 2 ||
            vectorWidth == 8,
            "Invalid FP16 vector width"
        );
    }
    else
    {
        TORCH_CHECK(
            vectorWidth == 0 ||
            vectorWidth == 1 ||
            vectorWidth == 4,
            "Invalid FP32 vector width"
        );
    }

    // STEP 3: Set CUDA device
    const c10::cuda::CUDAGuard deviceGuard(
        G.device()
    );

    // STEP 4: Allocate output tensor
    auto Y = at::empty_like(G);

    int64_t numElements = G.numel();

    if(numElements == 0)
    {
        return Y;
    }

    // STEP 5: Get current CUDA stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    // STEP 6: Dispatch block size
    switch(blockSize)
    {
        case 64:
            launchSwiGLU<64>(
                G, U, Y, numElements, vectorWidth, stream
            );
            break;

        case 128:
            launchSwiGLU<128>(
                G, U, Y, numElements, vectorWidth, stream
            );
            break;

        case 256:
            launchSwiGLU<256>(
                G, U, Y, numElements, vectorWidth, stream
            );
            break;

        case 512:
            launchSwiGLU<512>(
                G, U, Y, numElements, vectorWidth, stream
            );
            break;
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}

// Final parameter selection
std::pair<int64_t, int64_t> selectSwiGLUConfig(
    const at::Tensor& G
)
{
    int64_t numElements = G.numel();

    // FP16 Decode
    if(G.scalar_type() == at::kHalf &&
       G.dim() >= 1 &&
       G.size(-1) == 4864 &&
       numElements == 4864)
    {
        return {64, 1};
    }

    // FP32 large input
    if(G.scalar_type() == at::kFloat &&
       numElements >= 2048 * 4864)
    {
        return {512, 1};
    }

    // Default vectorized path
    return {256, 0};
}

// Final CUDA Launcher
at::Tensor swigluFinal(
    at::Tensor G,
    at::Tensor U
)
{
    auto config = selectSwiGLUConfig(G);

    return swigluV5(
        G, U, config.first, config.second
    );
}
