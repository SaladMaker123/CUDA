#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstddef>
#include <limits>

constexpr int BLOCK_SIZE = 256;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
constexpr unsigned int FULL_MASK = 0xffffffffu;
// V4 fallback
at::Tensor gemvV4(at::Tensor W, at::Tensor X);
// Warp sum reduction
static __device__ __forceinline__
float warpReduceSum(float val)
{
    #pragma unroll
    for(int stride = WARP_SIZE / 2;stride > 0;stride /= 2)
    {
        val += __shfl_down_sync(FULL_MASK, val, stride);
    }
    return val;
}
// Unpack two FP16 elements and accumulate
static __device__ __forceinline__
float accumulatePair(
    unsigned int w,
    unsigned int x,
    float sum
)
{
    float w0 = __half2float(__ushort_as_half(static_cast<unsigned short>(w & 0xffffu)));
    float w1 = __half2float(__ushort_as_half(static_cast<unsigned short>(w >> 16)));
    float x0 = __half2float(__ushort_as_half(static_cast<unsigned short>(x & 0xffffu)));
    float x1 = __half2float(__ushort_as_half(static_cast<unsigned short>(x >> 16)));
    sum = fmaf(w0, x0, sum);
    sum = fmaf(w1, x1, sum);
    return sum;
}
// V5: Shared Memory Caching
template<int VEC>
__global__ void gemvV5Kernel(
    const __half* __restrict__ W,
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t N,
    int64_t K
)
{
    static_assert(VEC == 1 || VEC == 2 || VEC == 4 || VEC == 8);
    // STEP 1: Allocate shared memory
    extern __shared__ __align__(16) __half sX[];
    // STEP 2: Calculate thread mapping
    int tid = threadIdx.x;

    int lane = tid % WARP_SIZE;
    int warpId = tid / WARP_SIZE;
    int64_t row =static_cast<int64_t>(blockIdx.x) * NUM_WARPS + warpId;
    // STEP 3: Cooperatively cache input vector
    for(int64_t k = tid * VEC;k < K;k += BLOCK_SIZE * VEC)
    {
        if constexpr(VEC == 8)
        {
            uint4 x = *reinterpret_cast<const uint4*>(X + k);
            *reinterpret_cast<uint4*>(sX + k) = x;
        }
        else if constexpr(VEC == 4)
        {
            uint2 x =*reinterpret_cast<const uint2*>(X + k);
            *reinterpret_cast<uint2*>(sX + k) = x;
        }
        else if constexpr(VEC == 2)
        {
            unsigned int x = *reinterpret_cast<const unsigned int*>(X + k);
            *reinterpret_cast<unsigned int*>(sX + k) = x;
        }
        else
        {
            sX[k] = X[k];
        }
    }
    __syncthreads();
    // STEP 4: Check output row
    if(row >= N)
    {
        return;
    }
    // STEP 5: Get weight row
    const __half* WRow = W + row * K;
    // STEP 6: Vectorized load and FP32 accumulation
    float sum = 0.0f;
    for(int64_t k = lane * VEC; k < K;k += WARP_SIZE * VEC)
    {
        if constexpr(VEC == 8)
        {
            uint4 w = *reinterpret_cast<const uint4*>(WRow + k);
            uint4 x = *reinterpret_cast<const uint4*>(sX + k);
            sum = accumulatePair(w.x, x.x, sum);
            sum = accumulatePair(w.y, x.y, sum);
            sum = accumulatePair(w.z, x.z, sum);
            sum = accumulatePair(w.w, x.w, sum);
        }
        else if constexpr(VEC == 4)
        {
            uint2 w = *reinterpret_cast<const uint2*>(WRow + k);
            uint2 x = *reinterpret_cast<const uint2*>(sX + k);
            sum = accumulatePair(w.x, x.x, sum);
            sum = accumulatePair(w.y, x.y, sum);
        }
        else if constexpr(VEC == 2)
        {
            unsigned int w =*reinterpret_cast<const unsigned int*>(WRow + k);
            unsigned int x =*reinterpret_cast<const unsigned int*>(sX + k);
            sum = accumulatePair(w, x, sum);
        }
        else
        {
            float w = __half2float(WRow[k]);
            float x = __half2float(sX[k]);
            sum = fmaf(w, x, sum);
        }
    }
    // STEP 7: Warp-level reduction
    sum = warpReduceSum(sum);
    // STEP 8: Convert to FP16 and store
    if(lane == 0)
    {
        Y[row] = __float2half_rn(sum);
    }
}
// Check vector alignment
template<int VEC>
static bool isAligned(
    const __half* W,
    const __half* X,
    int64_t K
)
{
    constexpr int ALIGN_BYTES =
        VEC * sizeof(__half);

    return
        K % VEC == 0 &&
        reinterpret_cast<uintptr_t>(W)
            % ALIGN_BYTES == 0 &&
        reinterpret_cast<uintptr_t>(X)
            % ALIGN_BYTES == 0;
}


// Launcher
at::Tensor gemvV5(at::Tensor W, at::Tensor X)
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


    // STEP 5: Check shared memory capacity
    const auto* props =
        at::cuda::getCurrentDeviceProperties();

    std::size_t maxSharedBytes =
        props->sharedMemPerBlock;

    if(K > static_cast<int64_t>(
        maxSharedBytes / sizeof(__half)))
    {
        return gemvV4(W, X);
    }

    std::size_t sharedBytes =
        static_cast<std::size_t>(K) * sizeof(__half);


    // STEP 6: Allocate output
    auto Y = at::empty({N}, W.options());


    // STEP 7: Calculate grid size
    int64_t gridSize =
        (N - 1) / NUM_WARPS + 1;

    TORCH_CHECK(
        gridSize <= std::numeric_limits<int>::max(),
        "Grid size is too large"
    );

    dim3 block(BLOCK_SIZE);
    dim3 grid(static_cast<unsigned int>(gridSize));


    // STEP 8: Get current CUDA stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();


    // STEP 9: Get pointers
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


    // STEP 10: Dispatch vector width
    if(isAligned<8>(WPtr, XPtr, K))
    {
        gemvV5Kernel<8>
            <<<grid, block, sharedBytes, stream>>>(
                WPtr, XPtr, YPtr, N, K
            );
    }
    else if(isAligned<4>(WPtr, XPtr, K))
    {
        gemvV5Kernel<4>
            <<<grid, block, sharedBytes, stream>>>(
                WPtr, XPtr, YPtr, N, K
            );
    }
    else if(isAligned<2>(WPtr, XPtr, K))
    {
        gemvV5Kernel<2>
            <<<grid, block, sharedBytes, stream>>>(
                WPtr, XPtr, YPtr, N, K
            );
    }
    else
    {
        gemvV5Kernel<1>
            <<<grid, block, sharedBytes, stream>>>(
                WPtr, XPtr, YPtr, N, K
            );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}
