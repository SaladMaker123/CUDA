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
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

constexpr unsigned int FULL_MASK = 0xffffffffu;
// Warp sum reduction
static __device__ __forceinline__
float warpReduceSum(float val)
{
    #pragma unroll
    for(int stride = WARP_SIZE / 2;stride > 0;stride /= 2)
    {
        val += __shfl_down_sync(FULL_MASK,val,stride);
    }
    return val;
}
// V2: Warp Shuffle Reduction
__global__ void gemvV2Kernel(
    const __half* __restrict__ W,
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t N,
    int64_t K
)
{
    __shared__ float sSum[NUM_WARPS];
    // STEP 1: Calculate thread mapping
    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warpId = tid / WARP_SIZE;
    int64_t row = blockIdx.x;
    if(row >= N)
    {
        return;
    }
    // STEP 2: Get weight row
    const __half* WRow = W + row * K;
    // STEP 3: FP32 local accumulation
    float sum = 0.0f;
    for(int64_t k = tid;k < K; k += BLOCK_SIZE)
    {
        float w = __half2float(WRow[k]);
        float x = __half2float(X[k]);
        sum = fmaf(w,x,sum);
    }
    // STEP 4: Warp-level reduction
    sum = warpReduceSum(sum);
    // STEP 5: Store warp partial sums
    if(lane == 0)
    {
        sSum[warpId] = sum;
    }
    __syncthreads();
    // STEP 6: Block-level reduction
    if(warpId == 0)
    {
        sum = lane < NUM_WARPS ? sSum[lane] : 0.0f;
        sum = warpReduceSum(sum);
        // STEP 7: Convert to FP16 and store
        if(lane == 0)
        {
            Y[row] = __float2half_rn(sum);
        }
    }
}
// Launcher
at::Tensor gemvV2(at::Tensor W, at::Tensor X)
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
    int64_t gridSize = N;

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
    gemvV2Kernel<<<grid, block, 0, stream>>>(
        WPtr,
        XPtr,
        YPtr,
        N,
        K
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}
