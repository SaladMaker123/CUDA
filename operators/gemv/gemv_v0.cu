#include <ATen/ATen.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <limits>
constexpr int BLOCK_SIZE = 256;

// V0: Naive GEMV
__global__ void gemvV0Kernel(
    const __half* __restrict__ W,
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t N,
    int64_t K
)
{
    // STEP 1: Calculate output row
    int64_t row = static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE + threadIdx.x;
    if(row >= N)
    {
        return;
    }
    // STEP 2: Get weight row
    const __half* WRow = W + row * K;
    // STEP 3: FP32 accumulation
    float sum = 0.0f;
    for(int64_t k = 0;k < K;k++)
    {
        float w = __half2float(WRow[k]);
        float x = __half2float(X[k]);
        sum = fmaf(w,x,sum);
    }
    // STEP 4: Convert to FP16 and store
    Y[row] = __float2half_rn(sum);
}
// Launcher
at::Tensor gemvV0(at::Tensor W, at::Tensor X)
{
    // STEP 1: Check input
    TORCH_CHECK(
        W.is_cuda() && X.is_cuda(),
        "W and X must be CUDA tensors"
    );

    TORCH_CHECK(
        W.device() == X.device(),
        "W and X must be on the same device"
    );

    TORCH_CHECK(
        W.scalar_type() == at::kHalf &&
        X.scalar_type() == at::kHalf,
        "Only FP16 is supported"
    );

    TORCH_CHECK(
        W.dim() == 2,
        "W must have shape [N, K]"
    );

    TORCH_CHECK(
        X.dim() == 1,
        "X must have shape [K]"
    );

    TORCH_CHECK(
        W.is_contiguous() && X.is_contiguous(),
        "W and X must be contiguous"
    );

    // STEP 2: Get dimensions
    int64_t N = W.size(0);
    int64_t K = W.size(1);

    TORCH_CHECK(
        X.size(0) == K,
        "Input dimension mismatch"
    );

    // STEP 3: Set CUDA device
    const c10::cuda::CUDAGuard deviceGuard(
        W.device()
    );

    // STEP 4: Handle empty input
    if(N == 0)
    {
        return at::empty({N}, W.options());
    }

    if(K == 0)
    {
        return at::zeros({N}, W.options());
    }

    // STEP 5: Allocate output
    auto Y = at::empty({N}, W.options());

    // STEP 6: Calculate grid size
    int64_t gridSize =(N - 1) / BLOCK_SIZE + 1;
    TORCH_CHECK(
        gridSize <= std::numeric_limits<int>::max(),
        "Grid size is too large"
    );

    dim3 block(BLOCK_SIZE);
    dim3 grid(static_cast<unsigned int>(gridSize));

    // STEP 7: Get current CUDA stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    // STEP 8: Get pointers
    const __half* WPtr =
        reinterpret_cast<const __half*>(
            W.data_ptr<at::Half>()
        );

    const __half* XPtr =
        reinterpret_cast<const __half*>(
            X.data_ptr<at::Half>()
        );

    __half* YPtr =
        reinterpret_cast<__half*>(
            Y.data_ptr<at::Half>()
        );

    // STEP 9: Launch kernel
    gemvV0Kernel<<<grid, block, 0, stream>>>(
        WPtr,
        XPtr,
        YPtr,
        N,
        K
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}
