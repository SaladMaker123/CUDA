#include <ATen/ATen.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

#include "softmax.cuh"

namespace of = oneflow::cuda::softmax;

at::Tensor softmaxOneFlow(at::Tensor X)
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

    const half* XPtr =
        reinterpret_cast<const half*>(
            X.data_ptr<at::Half>()
        );

    half* YPtr =
        reinterpret_cast<half*>(
            Y.data_ptr<at::Half>()
        );

    if(N % 2 == 0)
    {
        TORCH_CHECK(
            reinterpret_cast<uintptr_t>(XPtr) % 4 == 0,
            "OneFlow requires aligned input"
        );
    }

    using Load = of::DirectLoad<half, float>;
    using Store = of::DirectStore<float, half>;

    Load load(XPtr, N);
    Store store(YPtr, N);

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    C10_CUDA_CHECK(
        (of::DispatchSoftmax<Load, Store, float>(
            stream,
            load,
            store,
            M,
            N
        ))
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}
