#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cublas_v2.h>

#include <cstdint>
#include <cmath>
#include <limits>
#include <algorithm>


constexpr int BLOCK_SIZE = 256;


// Existing Softmax Final Interface

at::Tensor softmaxFinal(at::Tensor X);


// cuBLAS Status Check

static void checkCublas(cublasStatus_t status)
{
    TORCH_CHECK(
        status == CUBLAS_STATUS_SUCCESS,
        "cuBLAS error: ",
        static_cast<int>(status)
    );
}


// Causal Mask Kernel

__global__ void prefillCausalMaskV0Kernel(
    __half* __restrict__ A,
    int64_t S,
    int64_t total
)
{
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x)
        * blockDim.x + threadIdx.x;

    const int64_t stride =
        static_cast<int64_t>(gridDim.x)
        * blockDim.x;

    for(int64_t idx = tid;
        idx < total;
        idx += stride)
    {
        const int64_t col = idx % S;

        const int64_t row = (idx / S) % S;

        if(col > row)
        {
            A[idx] = __float2half_rn(
                -CUDART_INF_F
            );
        }
    }
}


// V0: Unfused Prefill Attention

at::Tensor prefillAttentionV0(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    bool causal
)
{
    // STEP 1: Check input

    TORCH_CHECK(
        Q.is_cuda() &&
        K.is_cuda() &&
        V.is_cuda(),
        "Q, K and V must be CUDA tensors"
    );

    TORCH_CHECK(
        Q.device() == K.device() &&
        Q.device() == V.device(),
        "Q, K and V must be on the same device"
    );

    TORCH_CHECK(
        Q.scalar_type() == at::kHalf &&
        K.scalar_type() == at::kHalf &&
        V.scalar_type() == at::kHalf,
        "Only FP16 is supported"
    );

    TORCH_CHECK(
        Q.dim() == 4 &&
        K.dim() == 4 &&
        V.dim() == 4,
        "Expected BHSD layout"
    );

    TORCH_CHECK(
        Q.is_contiguous() &&
        K.is_contiguous() &&
        V.is_contiguous(),
        "Q, K and V must be contiguous"
    );


    // STEP 2: Get dimensions

    const int64_t B = Q.size(0);
    const int64_t H_Q = Q.size(1);
    const int64_t S = Q.size(2);
    const int64_t D = Q.size(3);

    const int64_t H_KV = K.size(1);

    TORCH_CHECK(
        B > 0 &&
        H_Q > 0 &&
        H_KV > 0 &&
        S > 0 &&
        D > 0,
        "All dimensions must be positive"
    );

    TORCH_CHECK(
        H_Q % H_KV == 0,
        "H_Q must be divisible by H_KV"
    );

    TORCH_CHECK(
        K.size(0) == B &&
        K.size(2) == S &&
        K.size(3) == D,
        "Invalid K shape"
    );

    TORCH_CHECK(
        V.sizes() == K.sizes(),
        "K and V must have the same shape"
    );


    // STEP 3: GQA parameters

    const int64_t GROUP_SIZE =
        H_Q / H_KV;

    const int64_t M =
        GROUP_SIZE * S;

    const int64_t BATCH_COUNT =
        B * H_KV;

    const int64_t INT_MAX_VALUE =
        std::numeric_limits<int>::max();

    TORCH_CHECK(
        M <= INT_MAX_VALUE &&
        S <= INT_MAX_VALUE &&
        D <= INT_MAX_VALUE &&
        BATCH_COUNT <= INT_MAX_VALUE,
        "cuBLAS dimensions are too large"
    );


    // STEP 4: Matrix strides

    const int64_t strideQ = M * D;

    const int64_t strideK = S * D;

    const int64_t strideV = S * D;

    const int64_t strideA = M * S;

    const int64_t strideP = M * S;

    const int64_t strideO = M * D;


    // STEP 5: Set CUDA device and stream

    const c10::cuda::CUDAGuard deviceGuard(
        Q.device()
    );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            Q.get_device()
        ).stream();

    cublasHandle_t handle =
        at::cuda::getCurrentCUDABlasHandle();

    cublasPointerMode_t pointerMode;

    checkCublas(
        cublasGetPointerMode(
            handle,
            &pointerMode
        )
    );

    TORCH_CHECK(
        pointerMode == CUBLAS_POINTER_MODE_HOST,
        "Expected cuBLAS host pointer mode"
    );


    // STEP 6: Allocate output and scores

    auto A = at::empty(
        {B * H_Q * S, S},
        Q.options()
    );

    auto O = at::empty_like(Q);


    // STEP 7: Get pointers

    const __half* QPtr =
        reinterpret_cast<const __half*>(
            Q.data_ptr<at::Half>()
        );

    const __half* KPtr =
        reinterpret_cast<const __half*>(
            K.data_ptr<at::Half>()
        );

    const __half* VPtr =
        reinterpret_cast<const __half*>(
            V.data_ptr<at::Half>()
        );

    __half* APtr =
        reinterpret_cast<__half*>(
            A.data_ptr<at::Half>()
        );

    __half* OPtr =
        reinterpret_cast<__half*>(
            O.data_ptr<at::Half>()
        );


    // STEP 8: Scaling parameters

    const float scale =
        1.0f / std::sqrt(
            static_cast<float>(D)
        );

    const float zero = 0.0f;

    const float one = 1.0f;


    // STEP 9: Batched QK^T + Scaling
    //
    // Row-major:
    // A[M,S] = scale * Q[M,D] * K^T[D,S]
    //
    // Column-major:
    // A^T[S,M] = scale * K[S,D] * Q^T[D,M]

    checkCublas(
        cublasGemmStridedBatchedEx(
            handle,

            CUBLAS_OP_T,
            CUBLAS_OP_N,

            static_cast<int>(S),
            static_cast<int>(M),
            static_cast<int>(D),

            &scale,

            KPtr,
            CUDA_R_16F,
            static_cast<int>(D),
            strideK,

            QPtr,
            CUDA_R_16F,
            static_cast<int>(D),
            strideQ,

            &zero,

            APtr,
            CUDA_R_16F,
            static_cast<int>(S),
            strideA,

            static_cast<int>(BATCH_COUNT),

            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        )
    );


    // STEP 10: Causal Mask

    if(causal)
    {
        const int64_t total = A.numel();

        const int64_t requiredBlocks =
            (total - 1) / BLOCK_SIZE + 1;

        const int gridSize =
            static_cast<int>(
                std::min<int64_t>(
                    requiredBlocks,
                    65535
                )
            );

        prefillCausalMaskV0Kernel
            <<<gridSize,
               BLOCK_SIZE,
               0,
               stream>>>(
                APtr,
                S,
                total
            );

        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }


    // STEP 11: Softmax

    auto P = softmaxFinal(A);

    const __half* PPtr =
        reinterpret_cast<const __half*>(
            P.data_ptr<at::Half>()
        );


    // STEP 12: Batched PV
    //
    // Row-major:
    // O[M,D] = P[M,S] * V[S,D]
    //
    // Column-major:
    // O^T[D,M] = V^T[D,S] * P^T[S,M]

    checkCublas(
        cublasGemmStridedBatchedEx(
            handle,

            CUBLAS_OP_N,
            CUBLAS_OP_N,

            static_cast<int>(D),
            static_cast<int>(M),
            static_cast<int>(S),

            &one,

            VPtr,
            CUDA_R_16F,
            static_cast<int>(D),
            strideV,

            PPtr,
            CUDA_R_16F,
            static_cast<int>(S),
            strideP,

            &zero,

            OPtr,
            CUDA_R_16F,
            static_cast<int>(D),
            strideO,

            static_cast<int>(BATCH_COUNT),

            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        )
    );

    return O;
}