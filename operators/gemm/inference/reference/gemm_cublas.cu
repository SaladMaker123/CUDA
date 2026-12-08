#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <cstdint>
#include <limits>


at::Tensor gemmCublas(
    at::Tensor X,
    at::Tensor W
)
{
    TORCH_CHECK(
        X.is_cuda() && W.is_cuda(),
        "X and W must be CUDA tensors"
    );

    TORCH_CHECK(
        X.device() == W.device(),
        "X and W must be on the same device"
    );

    TORCH_CHECK(
        X.scalar_type() == at::kHalf &&
        W.scalar_type() == at::kHalf,
        "X and W must be FP16"
    );

    TORCH_CHECK(
        X.dim() == 2 && W.dim() == 2,
        "Expected X[M,K] and W[N,K]"
    );

    TORCH_CHECK(
        X.is_contiguous() &&
        W.is_contiguous(),
        "X and W must be contiguous"
    );

    const int64_t M = X.size(0);
    const int64_t N = W.size(0);
    const int64_t K = X.size(1);

    TORCH_CHECK(
        W.size(1) == K,
        "X and W shape mismatch"
    );

    const c10::cuda::CUDAGuard deviceGuard(
        X.device()
    );

    if (M == 0 || N == 0)
        return at::empty({M, N}, X.options());

    if (K == 0)
        return at::zeros({M, N}, X.options());

    TORCH_CHECK(
        M <= std::numeric_limits<int>::max() &&
        N <= std::numeric_limits<int>::max() &&
        K <= std::numeric_limits<int>::max(),
        "Dimensions exceed cuBLAS integer limits"
    );

    auto Y = at::empty(
        {M, N},
        X.options()
    );

    cublasHandle_t handle =
        at::cuda::getCurrentCUDABlasHandle();

    cublasPointerMode_t pointerMode;

    TORCH_CHECK(
        cublasGetPointerMode(handle, &pointerMode)
            == CUBLAS_STATUS_SUCCESS,
        "Cannot get cuBLAS pointer mode"
    );

    TORCH_CHECK(
        pointerMode == CUBLAS_POINTER_MODE_HOST,
        "Expected cuBLAS host pointer mode"
    );

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasStatus_t status = cublasGemmEx(
        handle,

        CUBLAS_OP_T,
        CUBLAS_OP_N,

        static_cast<int>(N),
        static_cast<int>(M),
        static_cast<int>(K),

        &alpha,

        W.data_ptr<at::Half>(),
        CUDA_R_16F,
        static_cast<int>(K),

        X.data_ptr<at::Half>(),
        CUDA_R_16F,
        static_cast<int>(K),

        &beta,

        Y.data_ptr<at::Half>(),
        CUDA_R_16F,
        static_cast<int>(N),

        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT
    );

    TORCH_CHECK(
        status == CUBLAS_STATUS_SUCCESS,
        "cublasGemmEx failed: ",
        static_cast<int>(status)
    );

    return Y;
}