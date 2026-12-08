#include <ATen/ATen.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>

#include <cstdint>
#include <limits>

namespace
{

// MMA Tile
constexpr int WM = 16;
constexpr int WN = 8;
constexpr int WK = 16;

// Warp Tile
constexpr int WARP_TILE_M = 64;
constexpr int WARP_TILE_N = 32;

// Block Tile
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 32;

// Warp Mapping
constexpr int WARP_SIZE = 32;
constexpr int WARP_NUM_M = BM / WARP_TILE_M;
constexpr int WARP_NUM_N = BN / WARP_TILE_N;
constexpr int WARPS = WARP_NUM_M * WARP_NUM_N;
constexpr int THREADS = WARPS * WARP_SIZE;

// Tiles per Warp
constexpr int FM = WARP_TILE_M / WM;
constexpr int FN = WARP_TILE_N / WN;
constexpr int B_PAIRS = FN / 2;
constexpr int K_TILES = BK / WK;

// Vector Width
constexpr int VEC = 8;

// Shared Memory Layout
constexpr int SWIZZLE_SIZE = 8;
constexpr int SHARED_COLS = 64;

constexpr int X_SHARED_ROWS =
    BM * BK / SHARED_COLS;

constexpr int W_SHARED_ROWS =
    BN * BK / SHARED_COLS;


// Shared Memory Swizzle
__device__ __forceinline__
void swizzle(
    int row,
    int col,
    int& newRow,
    int& newCol
)
{
    newRow = row / 2;

    const int mergedCol =
        (row % 2) * BK + col;

    const int chunk =
        mergedCol / SWIZZLE_SIZE;

    const int offset =
        mergedCol % SWIZZLE_SIZE;

    const int mask = newRow % 8;

    const int newChunk = chunk ^ mask;

    newCol =
        newChunk * SWIZZLE_SIZE + offset;
}


// Shared Memory Address
__device__ __forceinline__
uint32_t sharedAddr(const void* ptr)
{
    return static_cast<uint32_t>(
        __cvta_generic_to_shared(ptr)
    );
}


// Shared Memory -> Registers
__device__ __forceinline__
void ldmatrixX4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    const void* ptr
)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0, %1, %2, %3}, [%4];\n"

        : "=r"(r0), "=r"(r1),
          "=r"(r2), "=r"(r3)

        : "r"(sharedAddr(ptr))
    );
}


// Tensor Core MMA
__device__ __forceinline__
void mma(
    float (&acc)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"

        : "+f"(acc[0]), "+f"(acc[1]),
          "+f"(acc[2]), "+f"(acc[3])

        : "r"(a0), "r"(a1),
          "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}


// Global Memory -> Shared Memory
template<int TILE_ROWS>
__device__ __forceinline__
void loadTile(
    const __half* __restrict__ src,
    __half (*dst)[SHARED_COLS],
    int rowBase,
    int64_t kBase,
    int rows,
    int K,
    int tid,
    bool vectorAligned
)
{
    constexpr int LOADS =
        TILE_ROWS * BK / (THREADS * VEC);

    #pragma unroll
    for (int i = 0; i < LOADS; ++i)
    {
        const int vecId =
            tid + i * THREADS;

        const int row =
            vecId / (BK / VEC);

        const int col =
            (vecId % (BK / VEC)) * VEC;

        const int globalRow =
            rowBase + row;

        const int64_t globalCol =
            kBase + col;

        int sharedRow;
        int sharedCol;

        swizzle(
            row, col,
            sharedRow, sharedCol
        );

        __half* dstPtr =
            &dst[sharedRow][sharedCol];

        // Aligned 128-bit asynchronous load
        if (vectorAligned &&
            globalRow < rows &&
            globalCol + VEC <= K)
        {
            const __half* srcPtr =
                src +
                static_cast<int64_t>(globalRow) * K +
                globalCol;

            __pipeline_memcpy_async(
                dstPtr,
                srcPtr,
                sizeof(float4)
            );
        }
        else
        {
            // Scalar fallback and boundary padding
            #pragma unroll
            for (int j = 0; j < VEC; ++j)
            {
                if (globalRow < rows &&
                    globalCol + j < K)
                {
                    dstPtr[j] =
                        src[
                            static_cast<int64_t>(
                                globalRow
                            ) * K +
                            globalCol + j
                        ];
                }
                else
                {
                    dstPtr[j] =
                        __float2half_rn(0.0f);
                }
            }
        }
    }
}


// Load W Registers
__device__ __forceinline__
void loadWRegisters(
    uint32_t (&reg)[B_PAIRS][4],
    const __half (*sW)[SHARED_COLS],
    int warpCol,
    int laneId,
    int kOffset
)
{
    #pragma unroll
    for (int j = 0; j < B_PAIRS; ++j)
    {
        const int wSharedRow =
            warpCol * WARP_TILE_N +
            j * WN * 2;

        const int wRow =
            wSharedRow +
            laneId % 8 +
            (laneId / 16) * 8;

        const int wCol =
            kOffset +
            ((laneId / 8) % 2) * 8;

        int sharedRow;
        int sharedCol;

        swizzle(
            wRow, wCol,
            sharedRow, sharedCol
        );

        ldmatrixX4(
            reg[j][0],
            reg[j][1],
            reg[j][2],
            reg[j][3],
            &sW[sharedRow][sharedCol]
        );
    }
}


// FP32 Accumulators -> FP16 Output
__device__ __forceinline__
void storePair(
    __half* __restrict__ Y,
    int row,
    int col,
    int M,
    int N,
    float value0,
    float value1
)
{
    if (row >= M || col >= N)
        return;

    const int64_t offset =
        static_cast<int64_t>(row) * N + col;

    if (col + 1 < N && N % 2 == 0)
    {
        *reinterpret_cast<__half2*>(
            &Y[offset]
        ) = __floats2half2_rn(
            value0, value1
        );
    }
    else
    {
        Y[offset] =
            __float2half_rn(value0);

        if (col + 1 < N)
        {
            Y[offset + 1] =
                __float2half_rn(value1);
        }
    }
}


// GEMM Kernel
__launch_bounds__(THREADS)
__global__ void gemmV0Kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int M,
    int N,
    int K,
    bool xAligned,
    bool wAligned
)
{
    // Shared Memory Double Buffering
    __shared__ __align__(32)
    __half sX[2][X_SHARED_ROWS][SHARED_COLS];

    __shared__ __align__(32)
    __half sW[2][W_SHARED_ROWS][SHARED_COLS];

    const int tid = threadIdx.x;

    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;

    const int warpId = tid / WARP_SIZE;
    const int laneId = tid % WARP_SIZE;

    const int warpRow = warpId / WARP_NUM_N;
    const int warpCol = warpId % WARP_NUM_N;

    // FP32 Accumulator Registers
    float acc[FM][FN][4] = {};

    const int PHASES =
        (K - 1) / BK + 1;


    // Prefetch Phase 0
    loadTile<BM>(
        X,
        sX[0],
        blockRow,
        0,
        M,
        K,
        tid,
        xAligned
    );

    loadTile<BN>(
        W,
        sW[0],
        blockCol,
        0,
        N,
        K,
        tid,
        wAligned
    );

    __pipeline_commit();


    // Main Loop
    for (int phase = 0;
         phase < PHASES;
         ++phase)
    {
        const int current = phase % 2;
        const int next = (phase + 1) % 2;

        // Wait for Current Buffer
        __pipeline_wait_prior(0);
        __syncthreads();


        // Prefetch Next Phase
        if (phase + 1 < PHASES)
        {
            const int64_t nextKBase =
                static_cast<int64_t>(
                    phase + 1
                ) * BK;

            loadTile<BM>(
                X,
                sX[next],
                blockRow,
                nextKBase,
                M,
                K,
                tid,
                xAligned
            );

            loadTile<BN>(
                W,
                sW[next],
                blockCol,
                nextKBase,
                N,
                K,
                tid,
                wAligned
            );

            __pipeline_commit();
        }


        // W Register Double Buffering
        uint32_t wReg[2][B_PAIRS][4];

        loadWRegisters(
            wReg[0],
            sW[current],
            warpCol,
            laneId,
            0
        );


        // Compute Current Phase
        #pragma unroll
        for (int kTile = 0;
             kTile < K_TILES;
             ++kTile)
        {
            const int kOffset =
                kTile * WK;

            const int currentReg =
                kTile % 2;

            const int nextReg =
                (kTile + 1) % 2;


            // Load X Registers
            uint32_t xReg[FM][4];

            #pragma unroll
            for (int i = 0; i < FM; ++i)
            {
                const int xSharedRow =
                    warpRow * WARP_TILE_M +
                    i * WM;

                const int xRow =
                    xSharedRow +
                    laneId % 16;

                const int xCol =
                    kOffset +
                    (laneId / 16) * 8;

                int sharedRow;
                int sharedCol;

                swizzle(
                    xRow, xCol,
                    sharedRow, sharedCol
                );

                ldmatrixX4(
                    xReg[i][0],
                    xReg[i][1],
                    xReg[i][2],
                    xReg[i][3],
                    &sX[current]
                       [sharedRow]
                       [sharedCol]
                );
            }


            // Prefetch Next W Registers
            if (kTile + 1 < K_TILES)
            {
                loadWRegisters(
                    wReg[nextReg],
                    sW[current],
                    warpCol,
                    laneId,
                    (kTile + 1) * WK
                );
            }


            // Tensor Core MMA
            #pragma unroll
            for (int j = 0;
                 j < B_PAIRS;
                 ++j)
            {
                #pragma unroll
                for (int i = 0;
                     i < FM;
                     ++i)
                {
                    // First W Matrix
                    mma(
                        acc[i][2 * j],
                        xReg[i][0],
                        xReg[i][1],
                        xReg[i][2],
                        xReg[i][3],
                        wReg[currentReg][j][0],
                        wReg[currentReg][j][1]
                    );

                    // Second W Matrix
                    mma(
                        acc[i][2 * j + 1],
                        xReg[i][0],
                        xReg[i][1],
                        xReg[i][2],
                        xReg[i][3],
                        wReg[currentReg][j][2],
                        wReg[currentReg][j][3]
                    );
                }
            }
        }
    }


    // Lane Mapping
    const int groupId = laneId / 4;
    const int threadId = laneId % 4;


    // Registers -> Global Memory
    #pragma unroll
    for (int i = 0; i < FM; ++i)
    {
        const int yRow =
            blockRow +
            warpRow * WARP_TILE_M +
            i * WM;

        #pragma unroll
        for (int j = 0; j < FN; ++j)
        {
            const int yCol =
                blockCol +
                warpCol * WARP_TILE_N +
                j * WN;

            const int row0 =
                yRow + groupId;

            const int row1 =
                yRow + groupId + 8;

            const int col =
                yCol + threadId * 2;

            storePair(
                Y,
                row0,
                col,
                M,
                N,
                acc[i][j][0],
                acc[i][j][1]
            );

            storePair(
                Y,
                row1,
                col,
                M,
                N,
                acc[i][j][2],
                acc[i][j][3]
            );
        }
    }
}

} // namespace


// PyTorch CUDA Launcher
at::Tensor gemmV0(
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
        M <= 65535LL * BM &&
        N <= std::numeric_limits<int>::max() &&
        K <= std::numeric_limits<int>::max(),
        "Matrix dimensions exceed kernel limits"
    );

    auto Y = at::empty(
        {M, N},
        X.options()
    );

    const __half* XPtr =
        reinterpret_cast<const __half*>(
            X.data_ptr<at::Half>()
        );

    const __half* WPtr =
        reinterpret_cast<const __half*>(
            W.data_ptr<at::Half>()
        );

    __half* YPtr =
        reinterpret_cast<__half*>(
            Y.data_ptr<at::Half>()
        );

    const bool xAligned =
        K % VEC == 0 &&
        reinterpret_cast<uintptr_t>(
            XPtr
        ) % 16 == 0;

    const bool wAligned =
        K % VEC == 0 &&
        reinterpret_cast<uintptr_t>(
            WPtr
        ) % 16 == 0;

    const dim3 block(THREADS);

    const dim3 grid(
        (N + BN - 1) / BN,
        (M + BM - 1) / BM
    );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            X.get_device()
        ).stream();

    gemmV0Kernel<<<grid, block, 0, stream>>>(
        XPtr,
        WPtr,
        YPtr,
        static_cast<int>(M),
        static_cast<int>(N),
        static_cast<int>(K),
        xAligned,
        wAligned
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}