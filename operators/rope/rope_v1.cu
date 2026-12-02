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

// V0 fallback declaration
std::pair<at::Tensor, at::Tensor> ropeV0(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor Cos,
    at::Tensor Sin
);

// FP32 rotation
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

// FP16 rotation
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

// RoPE V1: Template Specialization
template<typename T, int Hq, int Hk, int D>
__global__ void ropeV1Kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ Cos,
    const T* __restrict__ Sin,
    T* __restrict__ Qout,
    T* __restrict__ Kout,
    int64_t totalPairs
)
{
    // STEP 1: Global thread index
    int64_t idx =
        (int64_t)blockIdx.x * blockDim.x
        + threadIdx.x;

    if(idx >= totalPairs)
    {
        return;
    }

    // STEP 2: Thread mapping
    constexpr int64_t halfD = D / 2;
    constexpr int64_t H = Hq + Hk;

    constexpr int64_t pairsPerToken = H * halfD;

    int64_t tokenId = idx / pairsPerToken;

    int64_t headId =
        (idx % pairsPerToken) / halfD;

    int64_t pairId = idx % halfD;

    // STEP 3: Select Q or K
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

    // STEP 4: Calculate coefficient offset
    int64_t csOffset =
        tokenId * halfD + pairId;

    // STEP 5: Load input elements
    T x0 = X[offset + pairId];
    T x1 = X[offset + pairId + halfD];

    T c = Cos[csOffset];
    T s = Sin[csOffset];

    // STEP 6: Rotate the pair
    T y0, y1;

    rotatePair(x0, x1, c, s, y0, y1);

    // STEP 7: Store output elements
    Y[offset + pairId] = y0;
    Y[offset + pairId + halfD] = y1;
}


// Dispatch specialized kernels
template<typename T>
static void launchRopeV1(
    const T* Q,
    const T* K,
    const T* Cos,
    const T* Sin,
    T* Qout,
    T* Kout,
    int64_t D,
    int64_t totalPairs,
    dim3 grid,
    dim3 block,
    cudaStream_t stream
)
{
    if(D == 64)
    {
        ropeV1Kernel<T, 14, 2, 64>
            <<<grid, block, 0, stream>>>(
                Q,
                K,
                Cos,
                Sin,
                Qout,
                Kout,
                totalPairs
            );
    }
    else
    {
        ropeV1Kernel<T, 14, 2, 128>
            <<<grid, block, 0, stream>>>(
                Q,
                K,
                Cos,
                Sin,
                Qout,
                Kout,
                totalPairs
            );
    }
}


// RoPE V1 Launcher
std::pair<at::Tensor, at::Tensor> ropeV1(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor Cos,
    at::Tensor Sin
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

    // STEP 5: Fallback to V0
    if(Hq != 14 ||
       Hk != 2 ||
       (D != 64 && D != 128))
    {
        return ropeV0(Q, K, Cos, Sin);
    }

    // STEP 6: Set CUDA device
    const c10::cuda::CUDAGuard deviceGuard(
        Q.device()
    );

    // STEP 7: Allocate outputs
    auto QOut = at::empty_like(Q);
    auto KOut = at::empty_like(K);

    if(T == 0)
    {
        return {QOut, KOut};
    }

    // STEP 8: Calculate grid size
    int64_t totalPairs =
        Q.numel() / 2 + K.numel() / 2;

    int64_t numBlocks =
        totalPairs / BLOCK_SIZE
        + (totalPairs % BLOCK_SIZE != 0);

    TORCH_CHECK(
        numBlocks <= std::numeric_limits<int>::max(),
        "Grid size is too large"
    );

    dim3 block(BLOCK_SIZE);
    dim3 grid(static_cast<unsigned int>(numBlocks));

    // STEP 9: Get current CUDA stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    // STEP 10: Dispatch dtype
    if(Q.scalar_type() == at::kHalf)
    {
        launchRopeV1<__half>(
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
            totalPairs,
            grid,
            block,
            stream
        );
    }
    else
    {
        launchRopeV1<float>(
            Q.data_ptr<float>(),
            K.data_ptr<float>(),
            Cos.data_ptr<float>(),
            Sin.data_ptr<float>(),
            QOut.data_ptr<float>(),
            KOut.data_ptr<float>(),
            D,
            totalPairs,
            grid,
            block,
            stream
        );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {QOut, KOut};
}