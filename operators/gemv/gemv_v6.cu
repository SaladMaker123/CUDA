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

constexpr int ROWS_PER_WARP = 2;
constexpr int ROWS_PER_BLOCK = NUM_WARPS * ROWS_PER_WARP;

constexpr unsigned int FULL_MASK = 0xffffffffu;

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

// Unpack two FP16 elements
static __device__ __forceinline__
float2 unpackPair(unsigned int val)
{
    float2 result;
    result.x = __half2float(__ushort_as_half(static_cast<unsigned short>(val & 0xffffu)));
    result.y = __half2float(__ushort_as_half(static_cast<unsigned short>(val >> 16)));
    return result;
}

// Accumulate two rows with shared input
static __device__ __forceinline__
void accumulatePair(
    unsigned int w0,
    unsigned int w1,
    unsigned int x,
    float& sum0,
    float& sum1,
    bool hasRow1
)
{
    float2 xv = unpackPair(x);
    float2 wv0 = unpackPair(w0);
    sum0 = fmaf(wv0.x, xv.x, sum0);
    if(hasRow1)
    {
        float2 wv1 = unpackPair(w1);
        sum1 = fmaf(wv1.x, xv.x, sum1);
        sum0 = fmaf(wv0.y, xv.y, sum0);
        sum1 = fmaf(wv1.y, xv.y, sum1);
    }
    else
    {
        sum0 = fmaf(wv0.y, xv.y, sum0);
    }
}

// V6: Multi-row Processing
template<int VEC>
__global__ void gemvV6Kernel(
    const __half* __restrict__ W,
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int64_t N,
    int64_t K
)
{
    static_assert(VEC == 1 || VEC == 2 || VEC == 4 || VEC == 8);
    // STEP 1: Calculate thread mapping
    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warpId = tid / WARP_SIZE;

    int64_t row0 =static_cast<int64_t>(blockIdx.x)* ROWS_PER_BLOCK+ warpId * ROWS_PER_WARP;
    int64_t row1 = row0 + 1;
    if(row0 >= N)
    {
        return;
    }
    bool hasRow1 = row1 < N;
    // STEP 2: Get weight rows
    const __half* WRow0 = W + row0 * K;
    const __half* WRow1 = hasRow1 ? W + row1 * K : nullptr;
    // STEP 3: Initialize accumulators
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    // STEP 4: Vectorized load and multi-row accumulation
    for(int64_t k = lane * VEC;k < K;k += WARP_SIZE * VEC)
    {
        if constexpr(VEC == 8)
        {
            uint4 x = *reinterpret_cast<const uint4*>(X + k);
            uint4 w0 = *reinterpret_cast<const uint4*>(WRow0 + k);
            uint4 w1 = {};
            if(hasRow1)
            {
                w1 = *reinterpret_cast<const uint4*>(WRow1 + k);
            }
            accumulatePair(w0.x, w1.x, x.x,sum0, sum1, hasRow1);
            accumulatePair(w0.y, w1.y, x.y,sum0, sum1, hasRow1);
            accumulatePair(w0.z, w1.z, x.z,sum0, sum1, hasRow1);
            accumulatePair(w0.w, w1.w, x.w,sum0, sum1, hasRow1);
        }
        else if constexpr(VEC == 4)
        {
            uint2 x =*reinterpret_cast<const uint2*>(X + k);
            uint2 w0 =*reinterpret_cast<const uint2*>(WRow0 + k);
            uint2 w1 = {};
            if(hasRow1)
            {
                w1 = *reinterpret_cast<const uint2*>( WRow1 + k);
            }
            accumulatePair(w0.x, w1.x, x.x,sum0, sum1, hasRow1);
            accumulatePair(w0.y, w1.y, x.y,sum0, sum1, hasRow1);
        }
        else if constexpr(VEC == 2)
        {
            unsigned int x =*reinterpret_cast<const unsigned int*>(X + k);
            unsigned int w0 =*reinterpret_cast<const unsigned int*>(WRow0 + k);
            unsigned int w1 = 0;
            if(hasRow1)
            {
                w1 = *reinterpret_cast<const unsigned int*>(WRow1 + k);
            }
            accumulatePair(w0, w1, x,sum0, sum1, hasRow1);
        }
        else
        {
            float x = __half2float(X[k]);
            float w0 = __half2float(WRow0[k]);
            sum0 = fmaf(w0, x, sum0);
            if(hasRow1)
            {
                float w1 = __half2float(WRow1[k]);
                sum1 = fmaf(w1, x, sum1);
            }
        }
    }
    // STEP 5: Warp-level reduction
    sum0 = warpReduceSum(sum0);
    if(hasRow1)
    {
        sum1 = warpReduceSum(sum1);
    }
    // STEP 6: Convert to FP16 and store
    if(lane == 0)
    {
        Y[row0] = __float2half_rn(sum0);
        if(hasRow1)
        {
            Y[row1] = __float2half_rn(sum1);
        }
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
at::Tensor gemvV6(at::Tensor W, at::Tensor X)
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
    int64_t gridSize =
        (N - 1) / ROWS_PER_BLOCK + 1;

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


    // STEP 9: Dispatch vector width
    if(isAligned<8>(WPtr, XPtr, K))
    {
        gemvV6Kernel<8><<<grid, block, 0, stream>>>(
            WPtr, XPtr, YPtr, N, K
        );
    }
    else if(isAligned<4>(WPtr, XPtr, K))
    {
        gemvV6Kernel<4><<<grid, block, 0, stream>>>(
            WPtr, XPtr, YPtr, N, K
        );
    }
    else if(isAligned<2>(WPtr, XPtr, K))
    {
        gemvV6Kernel<2><<<grid, block, 0, stream>>>(
            WPtr, XPtr, YPtr, N, K
        );
    }
    else
    {
        gemvV6Kernel<1><<<grid, block, 0, stream>>>(
            WPtr, XPtr, YPtr, N, K
        );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}