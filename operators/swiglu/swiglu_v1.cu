#include <ATen/ATen.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cmath>
#include <limits>

constexpr int BLOCK_SIZE = 256;

// SwiGLU V1: Fast Math
template<typename T>
__global__ void swigluV1Kernel(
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

    // STEP 1: Load input elements
    float g = static_cast<float>(G[idx]);
    float u = static_cast<float>(U[idx]);

    // STEP 2: Fast approximate exponential
    float silu = g / (1.0f + __expf(-g));

    // STEP 3: Match Qwen2.5 rounding order
    T activated = static_cast<T>(silu);

    // STEP 4: Elementwise multiplication and store
    Y[idx] = static_cast<T>(
        static_cast<float>(activated) * u
    );
}


// CUDA Launcher
at::Tensor swigluV1(
    at::Tensor G,
    at::Tensor U
)
{
    // STEP 1: Check input tensors
    TORCH_CHECK(
        G.is_cuda(),
        "G must be a CUDA tensor"
    );

    TORCH_CHECK(
        U.is_cuda(),
        "U must be a CUDA tensor"
    );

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

    TORCH_CHECK(
        G.is_contiguous(),
        "G must be contiguous"
    );

    TORCH_CHECK(
        U.is_contiguous(),
        "U must be contiguous"
    );

    // STEP 2: Set CUDA device
    const c10::cuda::CUDAGuard deviceGuard(
        G.device()
    );

    // STEP 3: Allocate output tensor
    auto Y = at::empty_like(G);

    int64_t numElements = G.numel();

    if(numElements == 0)
    {
        return Y;
    }

    // STEP 4: Calculate grid size
    int64_t numBlocks =
        numElements / BLOCK_SIZE
        + (numElements % BLOCK_SIZE != 0);

    TORCH_CHECK(
        numBlocks <= std::numeric_limits<int>::max(),
        "Grid size is too large"
    );

    int gridSize = static_cast<int>(numBlocks);

    // STEP 5: Get current CUDA stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    // STEP 6: Launch kernel
    if(G.scalar_type() == at::kHalf)
    {
        swigluV1Kernel<c10::Half>
            <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                G.data_ptr<c10::Half>(),
                U.data_ptr<c10::Half>(),
                Y.data_ptr<c10::Half>(),
                numElements
            );
    }
    else
    {
        swigluV1Kernel<float>
            <<<gridSize, BLOCK_SIZE, 0, stream>>>(
                G.data_ptr<float>(),
                U.data_ptr<float>(),
                Y.data_ptr<float>(),
                numElements
            );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}