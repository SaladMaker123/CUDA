#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda/atomic>

#include <cstdint>
#include <limits>

constexpr int BLOCK_SIZE = 256;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
constexpr int SPLIT_K = 4;
constexpr unsigned int FULL_MASK = 0xffffffffu;

__device__ __forceinline__ float warpReduceSum(float val)
{
    for(int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    {
        val += __shfl_down_sync(FULL_MASK, val, offset);
    }

    return val;
}

// Single-Kernel Split-K
__global__ void gemvV8Kernel(
    const __half* __restrict__ W,
    const __half* __restrict__ X,
    float* __restrict__ partial,
    int* __restrict__ counter,
    __half* __restrict__ Y,
    int64_t N,
    int64_t K,
    int splitK)
{
    __shared__ float sSum[NUM_WARPS];

    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warpId = tid / WARP_SIZE;

    int64_t row = static_cast<int64_t>(blockIdx.x) / splitK;
    int splitId = blockIdx.x % splitK;

    int64_t splitSize = K / splitK;
    int64_t remainder = K % splitK;

    int64_t kBegin =
        splitId * splitSize +
        (splitId < remainder ? splitId : remainder);

    int64_t kEnd =
        kBegin + splitSize +
        (splitId < remainder ? 1 : 0);

    const __half* WRow = W + row * K;

    float sum = 0.0f;

    for(int64_t k = kBegin + tid; k < kEnd; k += BLOCK_SIZE)
    {
        float w = __half2float(WRow[k]);
        float x = __half2float(X[k]);

        sum = fmaf(w, x, sum);
    }

    sum = warpReduceSum(sum);

    if(lane == 0)
    {
        sSum[warpId] = sum;
    }

    __syncthreads();

    if(warpId == 0)
    {
        sum = lane < NUM_WARPS ? sSum[lane] : 0.0f;

        sum = warpReduceSum(sum);

        if(lane == 0)
        {
            // Publish the partial sum
            partial[
                static_cast<int64_t>(splitId) * N + row
            ] = sum;

            // Record block completion
            cuda::atomic_ref<int, cuda::thread_scope_device>
                rowCounter(counter[row]);

            int oldCount = rowCounter.fetch_add(
                1, cuda::memory_order_acq_rel
            );

            // Last completed block
            if(oldCount == splitK - 1)
            {
                float totalSum = 0.0f;

                for(int s = 0; s < splitK; ++s)
                {
                    totalSum += partial[
                        static_cast<int64_t>(s) * N + row
                    ];
                }

                Y[row] = __float2half_rn(totalSum);
            }
        }
    }
}

// Configurable launcher
at::Tensor gemvV8Split(
    at::Tensor W,
    at::Tensor X,
    int64_t splitK)
{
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
        "W and X must be FP16"
    );

    TORCH_CHECK(
        W.is_contiguous() && X.is_contiguous(),
        "W and X must be contiguous"
    );

    TORCH_CHECK(W.dim() == 2, "W must be 2D");
    TORCH_CHECK(X.dim() == 1, "X must be 1D");

    TORCH_CHECK(
        W.size(1) == X.size(0),
        "W and X shape mismatch"
    );

    TORCH_CHECK(
        splitK == 2 || splitK == 4 ||
        splitK == 8 || splitK == 16,
        "splitK must be 2, 4, 8 or 16"
    );

    const c10::cuda::CUDAGuard deviceGuard(W.device());

    int64_t N = W.size(0);
    int64_t K = W.size(1);

    if(N == 0)
    {
        return at::empty({N}, W.options());
    }

    if(K == 0)
    {
        return at::zeros({N}, W.options());
    }

    TORCH_CHECK(
        N <= std::numeric_limits<int>::max() / splitK,
        "Grid size overflow"
    );

    auto Y = at::empty({N}, W.options());

    auto partial = at::empty(
        {splitK, N},
        W.options().dtype(at::kFloat)
    );

    auto counter = at::empty(
        {N},
        W.options().dtype(at::kInt)
    );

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

    float* partialPtr = partial.data_ptr<float>();
    int* counterPtr = counter.data_ptr<int>();

    int gridSize = static_cast<int>(N * splitK);

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            W.get_device()
        ).stream();

    // Initialize counters
    C10_CUDA_CHECK(
        cudaMemsetAsync(
            counterPtr,
            0,
            static_cast<size_t>(N) * sizeof(int),
            stream
        )
    );

    gemvV8Kernel<<<gridSize, BLOCK_SIZE, 0, stream>>>(
        WPtr,
        XPtr,
        partialPtr,
        counterPtr,
        YPtr,
        N,
        K,
        static_cast<int>(splitK)
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}

// Default launcher
at::Tensor gemvV8(at::Tensor W, at::Tensor X)
{
    return gemvV8Split(W, X, SPLIT_K);
}