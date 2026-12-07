#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <cstdint>
#include <limits>

at::Tensor gemvCublas(at::Tensor W, at::Tensor X)
{
    TORCH_CHECK(
        W.is_cuda() && X.is_cuda(),
        "W and X must be CUDA tensors"
    );

    TORCH_CHECK(
        W.device() == X.device(),
        "Device mismatch"
    );

    TORCH_CHECK(
        W.scalar_type() == at::kHalf &&
        X.scalar_type() == at::kHalf,
        "Only FP16 is supported"
    );

    TORCH_CHECK(
        W.dim() == 2 && X.dim() == 1,
        "Expected W[N, K] and X[K]"
    );

    TORCH_CHECK(
        W.is_contiguous() && X.is_contiguous(),
        "W and X must be contiguous"
    );

    int64_t N = W.size(0);
    int64_t K = W.size(1);

    TORCH_CHECK(
        X.size(0) == K,
        "Input dimension mismatch"
    );

    const c10::cuda::CUDAGuard deviceGuard(
        W.device()
    );

    if(N == 0)
        return at::empty({N}, W.options());

    if(K == 0)
        return at::zeros({N}, W.options());

    TORCH_CHECK(
        N <= std::numeric_limits<int>::max() &&
        K <= std::numeric_limits<int>::max(),
        "Dimensions exceed cuBLAS integer limits"
    );

    auto Y = at::empty({N}, W.options());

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
        1,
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
