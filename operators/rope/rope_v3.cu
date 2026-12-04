#include <ATen/ATen.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <limits>
#include <utility>

constexpr int BLOCK_SIZE = 256;
constexpr int SMALL_BLOCK_SIZE = 32;

// V1 fallback declaration
std::pair<at::Tensor, at::Tensor> ropeV1(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor Cos,
    at::Tensor Sin
);

// Check 16-byte alignment
static bool isAligned16(const void* ptr)
{
    return reinterpret_cast<std::uintptr_t>(ptr)
           % 16 == 0;
}

// FP32 scalar rotation
static __device__ __forceinline__
void rotatePair(
    float x0,
    float x1,
    float c,
    float s,
    float& y0,
    float& y1
)
{
    y0 = __fsub_rn(
        __fmul_rn(x0, c),
        __fmul_rn(x1, s)
    );

    y1 = __fadd_rn(
        __fmul_rn(x1, c),
        __fmul_rn(x0, s)
    );
}

// FP16 scalar rotation
static __device__ __forceinline__
void rotatePair(
    __half x0,
    __half x1,
    __half c,
    __half s,
    __half& y0,
    __half& y1
)
{
    y0 = __hsub_rn(
        __hmul_rn(x0, c),
        __hmul_rn(x1, s)
    );

    y1 = __hadd_rn(
        __hmul_rn(x1, c),
        __hmul_rn(x0, s)
    );
}

// FP32: four pairs per vector
static __device__ __forceinline__
void rotateVector(
    float4 x0,
    float4 x1,
    float4 c,
    float4 s,
    float4& y0,
    float4& y1
)
{
    rotatePair(
        x0.x, x1.x, c.x, s.x,
        y0.x, y1.x
    );

    rotatePair(
        x0.y, x1.y, c.y, s.y,
        y0.y, y1.y
    );

    rotatePair(
        x0.z, x1.z, c.z, s.z,
        y0.z, y1.z
    );

    rotatePair(
        x0.w, x1.w, c.w, s.w,
        y0.w, y1.w
    );
}

// Extract low FP16 element
static __device__ __forceinline__
__half unpackLow(unsigned int value)
{
    return __ushort_as_half(
        static_cast<unsigned short>(value)
    );
}

// Extract high FP16 element
static __device__ __forceinline__
__half unpackHigh(unsigned int value)
{
    return __ushort_as_half(
        static_cast<unsigned short>(value >> 16)
    );
}

// Pack two FP16 elements into 32 bits
static __device__ __forceinline__
unsigned int packHalf(
    __half low,
    __half high
)
{
    return
        static_cast<unsigned int>(
            __half_as_ushort(low)
        )
        |
        (
            static_cast<unsigned int>(
                __half_as_ushort(high)
            ) << 16
        );
}

// Rotate two FP16 pairs
static __device__ __forceinline__
void rotateWord(
    unsigned int x0,
    unsigned int x1,
    unsigned int c,
    unsigned int s,
    unsigned int& y0,
    unsigned int& y1
)
{
    __half y0Low, y1Low;
    __half y0High, y1High;

    rotatePair(
        unpackLow(x0),
        unpackLow(x1),
        unpackLow(c),
        unpackLow(s),
        y0Low,
        y1Low
    );

    rotatePair(
        unpackHigh(x0),
        unpackHigh(x1),
        unpackHigh(c),
        unpackHigh(s),
        y0High,
        y1High
    );

    y0 = packHalf(y0Low, y0High);
    y1 = packHalf(y1Low, y1High);
}

// FP16: eight pairs per vector
static __device__ __forceinline__
void rotateVector(
    uint4 x0,
    uint4 x1,
    uint4 c,
    uint4 s,
    uint4& y0,
    uint4& y1
)
{
    rotateWord(
        x0.x, x1.x, c.x, s.x,
        y0.x, y1.x
    );

    rotateWord(
        x0.y, x1.y, c.y, s.y,
        y0.y, y1.y
    );

    rotateWord(
        x0.z, x1.z, c.z, s.z,
        y0.z, y1.z
    );

    rotateWord(
        x0.w, x1.w, c.w, s.w,
        y0.w, y1.w
    );
}

// RoPE V3: 128-bit Vectorization
template<typename T, typename V, int Hq, int Hk, int D>
__global__ void ropeV3Kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ Cos,
    const T* __restrict__ Sin,
    T* __restrict__ Qout,
    T* __restrict__ Kout,
    int64_t totalGroups
)
{
    // STEP 1: Compile-time constants
    constexpr int VEC = sizeof(V) / sizeof(T);

    constexpr int H = Hq + Hk;
    constexpr int halfD = D / 2;

    static_assert(sizeof(V) == 16);
    static_assert(halfD % VEC == 0);

    constexpr int groupsPerHead =
        halfD / VEC;

    constexpr int groupsPerToken =
        H * groupsPerHead;

    // STEP 2: Global thread index
    int64_t idx =
        (int64_t)blockIdx.x * blockDim.x
        + threadIdx.x;

    if(idx >= totalGroups)
    {
        return;
    }

    // STEP 3: Thread mapping
    int64_t tokenId =
        idx / groupsPerToken;

    int64_t headId =
        (idx % groupsPerToken)
        / groupsPerHead;

    int64_t groupId =
        idx % groupsPerHead;

    int64_t pairBase =
        groupId * VEC;

    // STEP 4: Select Q or K
    const T* X;
    T* Y;

    int64_t offset;

    if(headId < Hq)
    {
        X = Q;
        Y = Qout;

        offset = tokenId * Hq * D
                 + headId * D;
    }
    else
    {
        headId -= Hq;

        X = K;
        Y = Kout;

        offset = tokenId * Hk * D
                 + headId * D;
    }

    // STEP 5: Coefficient offset
    int64_t csOffset =
        tokenId * halfD + pairBase;

    // STEP 6: 128-bit vector loads
    V x0 = *reinterpret_cast<const V*>(
        X + offset + pairBase
    );

    V x1 = *reinterpret_cast<const V*>(
        X + offset + pairBase + halfD
    );

    V c = *reinterpret_cast<const V*>(
        Cos + csOffset
    );

    V s = *reinterpret_cast<const V*>(
        Sin + csOffset
    );

    // STEP 7: Rotate multiple pairs
    V y0, y1;

    rotateVector(x0, x1, c, s, y0, y1);

    // STEP 8: 128-bit vector stores
    *reinterpret_cast<V*>(
        Y + offset + pairBase
    ) = y0;

    *reinterpret_cast<V*>(
        Y + offset + pairBase + halfD
    ) = y1;
}

// Dispatch specialized kernels
template<typename T, typename V>
static void launchRopeV3(
    const T* Q,
    const T* K,
    const T* Cos,
    const T* Sin,
    T* Qout,
    T* Kout,
    int64_t D,
    int64_t totalGroups,
    dim3 grid,
    dim3 block,
    cudaStream_t stream
)
{
    if(D == 64)
    {
        ropeV3Kernel<T, V, 14, 2, 64>
            <<<grid, block, 0, stream>>>(
                Q,
                K,
                Cos,
                Sin,
                Qout,
                Kout,
                totalGroups
            );
    }
    else
    {
        ropeV3Kernel<T, V, 14, 2, 128>
            <<<grid, block, 0, stream>>>(
                Q,
                K,
                Cos,
                Sin,
                Qout,
                Kout,
                totalGroups
            );
    }
}

// Shared V3 Launcher
static std::pair<at::Tensor, at::Tensor>
ropeV3Impl(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor Cos,
    at::Tensor Sin,
    int blockSize
)
{
    // STEP 1: Check CUDA tensors
    TORCH_CHECK(
        Q.is_cuda() &&
        K.is_cuda() &&
        Cos.is_cuda() &&
        Sin.is_cuda(),
        "All inputs must be CUDA tensors"
    );

    TORCH_CHECK(
        Q.device() == K.device() &&
        Q.device() == Cos.device() &&
        Q.device() == Sin.device(),
        "All inputs must be on the same device"
    );

    // STEP 2: Check dtype
    TORCH_CHECK(
        Q.scalar_type() == at::kHalf ||
        Q.scalar_type() == at::kFloat,
        "Only FP16 and FP32 are supported"
    );

    TORCH_CHECK(
        Q.scalar_type() == K.scalar_type() &&
        Q.scalar_type() == Cos.scalar_type() &&
        Q.scalar_type() == Sin.scalar_type(),
        "All inputs must have the same dtype"
    );

    // STEP 3: Check dimensions
    TORCH_CHECK(
        Q.dim() == 3 && K.dim() == 3,
        "Q and K must have shape [T, H, D]"
    );

    TORCH_CHECK(
        Cos.dim() == 2 && Sin.dim() == 2,
        "Cos and Sin must have shape [T, D/2]"
    );

    int64_t T = Q.size(0);
    int64_t Hq = Q.size(1);
    int64_t Hk = K.size(1);
    int64_t D = Q.size(2);

    TORCH_CHECK(
        Hq > 0 && Hk > 0,
        "Number of heads must be positive"
    );

    TORCH_CHECK(
        D > 0 && D % 2 == 0,
        "Head dimension must be positive and even"
    );

    TORCH_CHECK(
        K.size(0) == T &&
        K.size(2) == D,
        "Q and K must have matching T and D"
    );

    TORCH_CHECK(
        Cos.size(0) == T &&
        Cos.size(1) == D / 2,
        "Invalid Cos shape"
    );

    TORCH_CHECK(
        Sin.sizes() == Cos.sizes(),
        "Cos and Sin must have the same shape"
    );

    // STEP 4: Check memory layout
    TORCH_CHECK(
        Q.is_contiguous() &&
        K.is_contiguous() &&
        Cos.is_contiguous() &&
        Sin.is_contiguous(),
        "All inputs must be contiguous"
    );

    // STEP 5: Shape fallback
    if(Hq != 14 ||
       Hk != 2 ||
       (D != 64 && D != 128))
    {
        return ropeV1(Q, K, Cos, Sin);
    }

    // STEP 6: Input alignment fallback
    if(!isAligned16(Q.data_ptr()) ||
       !isAligned16(K.data_ptr()) ||
       !isAligned16(Cos.data_ptr()) ||
       !isAligned16(Sin.data_ptr()))
    {
        return ropeV1(Q, K, Cos, Sin);
    }

    // STEP 7: Set CUDA device
    const c10::cuda::CUDAGuard deviceGuard(
        Q.device()
    );

    // STEP 8: Allocate outputs
    auto QOut = at::empty_like(Q);
    auto KOut = at::empty_like(K);

    if(T == 0)
    {
        return {QOut, KOut};
    }

    if(!isAligned16(QOut.data_ptr()) ||
       !isAligned16(KOut.data_ptr()))
    {
        return ropeV1(Q, K, Cos, Sin);
    }

    // STEP 9: Calculate grid size
    int64_t VEC =
        Q.scalar_type() == at::kHalf ? 8 : 4;

    int64_t totalPairs =
        Q.numel() / 2 + K.numel() / 2;

    int64_t totalGroups =
        totalPairs / VEC;

    int64_t numBlocks =
        totalGroups / blockSize
        + (totalGroups % blockSize != 0);

    TORCH_CHECK(
        numBlocks <= std::numeric_limits<int>::max(),
        "Grid size is too large"
    );

    dim3 block(blockSize);
    dim3 grid(static_cast<unsigned int>(numBlocks));

    // STEP 10: Get current CUDA stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    // STEP 11: Dispatch dtype
    if(Q.scalar_type() == at::kHalf)
    {
        launchRopeV3<__half, uint4>(
            reinterpret_cast<const __half*>(
                Q.data_ptr<at::Half>()
            ),
            reinterpret_cast<const __half*>(
                K.data_ptr<at::Half>()
            ),
            reinterpret_cast<const __half*>(
                Cos.data_ptr<at::Half>()
            ),
            reinterpret_cast<const __half*>(
                Sin.data_ptr<at::Half>()
            ),
            reinterpret_cast<__half*>(
                QOut.data_ptr<at::Half>()
            ),
            reinterpret_cast<__half*>(
                KOut.data_ptr<at::Half>()
            ),
            D,
            totalGroups,
            grid,
            block,
            stream
        );
    }
    else
    {
        launchRopeV3<float, float4>(
            Q.data_ptr<float>(),
            K.data_ptr<float>(),
            Cos.data_ptr<float>(),
            Sin.data_ptr<float>(),
            QOut.data_ptr<float>(),
            KOut.data_ptr<float>(),
            D,
            totalGroups,
            grid,
            block,
            stream
        );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {QOut, KOut};
}

// V3-B256
std::pair<at::Tensor, at::Tensor> ropeV3(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor Cos,
    at::Tensor Sin
)
{
    return ropeV3Impl(
        Q, K, Cos, Sin, BLOCK_SIZE
    );
}

// V3-B32
std::pair<at::Tensor, at::Tensor> ropeV3B32(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor Cos,
    at::Tensor Sin
)
{
    return ropeV3Impl(
        Q, K, Cos, Sin, SMALL_BLOCK_SIZE
    );
}// V3 configurable block size
std::pair<at::Tensor, at::Tensor>
ropeV3WithBlockSize(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor Cos,
    at::Tensor Sin,
    int blockSize
)
{
    TORCH_CHECK(
        blockSize == 32  ||
        blockSize == 64  ||
        blockSize == 128 ||
        blockSize == 256 ||
        blockSize == 512,
        "Unsupported block size"
    );

    return ropeV3Impl(
        Q,
        K,
        Cos,
        Sin,
        blockSize
    );
}
