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
#include <vector>
#include <type_traits>

namespace
{

constexpr int WM = 16;
constexpr int WN = 8;
constexpr int WK = 16;

constexpr int WARP_SIZE = 32;
constexpr int VEC = 8;

constexpr int SWIZZLE_SIZE = 8;
constexpr int SHARED_COLS = 64;


// Tile Configuration
template<
    int BLOCK_M,
    int BLOCK_N,
    int BLOCK_K,
    int WARP_M,
    int WARP_N
>
struct TileConfig
{
    static constexpr int BM = BLOCK_M;
    static constexpr int BN = BLOCK_N;
    static constexpr int BK = BLOCK_K;

    static constexpr int WARP_TILE_M = WARP_M;
    static constexpr int WARP_TILE_N = WARP_N;

    static constexpr int WARP_NUM_M =
        BM / WARP_TILE_M;

    static constexpr int WARP_NUM_N =
        BN / WARP_TILE_N;

    static constexpr int WARPS =
        WARP_NUM_M * WARP_NUM_N;

    static constexpr int THREADS =
        WARPS * WARP_SIZE;

    static constexpr int FM =
        WARP_TILE_M / WM;

    static constexpr int FN =
        WARP_TILE_N / WN;

    static constexpr int B_PAIRS = FN / 2;

    static constexpr int K_TILES = BK / WK;

    static constexpr int X_SHARED_ROWS =
        BM * BK / SHARED_COLS;

    static constexpr int W_SHARED_ROWS =
        BN * BK / SHARED_COLS;

    static constexpr int SMEM_BYTES =
        2 * (BM * BK + BN * BK) * sizeof(__half);

    static_assert(BM % WARP_TILE_M == 0);
    static_assert(BN % WARP_TILE_N == 0);

    static_assert(WARP_TILE_M % WM == 0);
    static_assert(WARP_TILE_N % (2 * WN) == 0);

    static_assert(BK == 32 || BK == 64);
    static_assert(BK % WK == 0);

    static_assert(BM * BK % SHARED_COLS == 0);
    static_assert(BN * BK % SHARED_COLS == 0);

    static_assert(THREADS >= 32);
    static_assert(THREADS <= 512);

    static_assert(SMEM_BYTES <= 48 * 1024);
};


// Shared Memory Swizzle
template<typename Config>
__device__ __forceinline__
void swizzle(
    int row,
    int col,
    int& newRow,
    int& newCol
)
{
    constexpr int BK = Config::BK;

    int mergedCol;

    if constexpr (BK == 32)
    {
        newRow = row / 2;

        mergedCol =
            (row % 2) * BK + col;
    }
    else
    {
        newRow = row;
        mergedCol = col;
    }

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
template<typename Config, int TILE_ROWS>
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
    constexpr int BK = Config::BK;

    constexpr int THREADS = Config::THREADS;

    constexpr int TOTAL_VECS =
        TILE_ROWS * BK / VEC;

    constexpr int LOADS =
        (TOTAL_VECS + THREADS - 1) / THREADS;

    #pragma unroll
    for (int i = 0; i < LOADS; ++i)
    {
        const int vecId =
            tid + i * THREADS;

        if (vecId >= TOTAL_VECS)
            continue;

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

        swizzle<Config>(
            row, col,
            sharedRow, sharedCol
        );

        __half* dstPtr =
            &dst[sharedRow][sharedCol];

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
template<typename Config>
__device__ __forceinline__
void loadWRegisters(
    uint32_t (&reg)[Config::B_PAIRS][4],
    const __half (*sW)[SHARED_COLS],
    int warpCol,
    int laneId,
    int kOffset
)
{
    constexpr int B_PAIRS =
        Config::B_PAIRS;

    constexpr int WARP_TILE_N =
        Config::WARP_TILE_N;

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

        swizzle<Config>(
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


// FP32 -> FP16 Output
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



// FP32 Partial Result Store
__device__ __forceinline__
void storePair(
    float* __restrict__ Y,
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
        *reinterpret_cast<float2*>(
            &Y[offset]
        ) = make_float2(value0, value1);
    }
    else
    {
        Y[offset] = value0;

        if (col + 1 < N)
            Y[offset + 1] = value1;
    }
}


// GEMM Final Kernel
template<typename Config, bool SPLIT_K = false>
__launch_bounds__(Config::THREADS)
__global__ void gemmFinalKernel(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    std::conditional_t<SPLIT_K, float, __half>*
        __restrict__ Y,
    int M,
    int N,
    int K,
    bool xAligned,
    bool wAligned
)
{
    constexpr int BM = Config::BM;
    constexpr int BN = Config::BN;
    constexpr int BK = Config::BK;

    constexpr int WARP_TILE_M =
        Config::WARP_TILE_M;

    constexpr int WARP_TILE_N =
        Config::WARP_TILE_N;

    constexpr int WARP_NUM_N =
        Config::WARP_NUM_N;

    constexpr int FM = Config::FM;
    constexpr int FN = Config::FN;

    constexpr int B_PAIRS =
        Config::B_PAIRS;

    constexpr int K_TILES =
        Config::K_TILES;

    constexpr int X_SHARED_ROWS =
        Config::X_SHARED_ROWS;

    constexpr int W_SHARED_ROWS =
        Config::W_SHARED_ROWS;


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

    const int warpRow =
        warpId / WARP_NUM_N;

    const int warpCol =
        warpId % WARP_NUM_N;

    float acc[FM][FN][4] = {};

    const int totalPhases =
        (K - 1) / BK + 1;

    int phaseBegin = 0;
    int phaseEnd = totalPhases;

    if constexpr (SPLIT_K)
    {
        const int splitId = blockIdx.z;
        const int splitCount = gridDim.z;

        phaseBegin =
            static_cast<int64_t>(splitId) *
            totalPhases / splitCount;

        phaseEnd =
            static_cast<int64_t>(splitId + 1) *
            totalPhases / splitCount;

        Y += static_cast<int64_t>(splitId) *
             M * N;
    }

    const int PHASES =
        phaseEnd - phaseBegin;

    const int64_t firstKBase =
        static_cast<int64_t>(phaseBegin) * BK;


    // Prefetch Phase 0
    loadTile<Config, BM>(
        X,
        sX[0],
        blockRow,
        firstKBase,
        M,
        K,
        tid,
        xAligned
    );

    loadTile<Config, BN>(
        W,
        sW[0],
        blockCol,
        firstKBase,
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

        __pipeline_wait_prior(0);
        __syncthreads();


        // Prefetch Next Phase
        if (phase + 1 < PHASES)
        {
            const int64_t nextKBase =
                (
                    static_cast<int64_t>(phaseBegin) +
                    phase + 1
                ) * BK;

            loadTile<Config, BM>(
                X,
                sX[next],
                blockRow,
                nextKBase,
                M,
                K,
                tid,
                xAligned
            );

            loadTile<Config, BN>(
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

        loadWRegisters<Config>(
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

            uint32_t xReg[FM][4];


            // Load X Registers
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

                swizzle<Config>(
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
                loadWRegisters<Config>(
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
                    mma(
                        acc[i][2 * j],
                        xReg[i][0],
                        xReg[i][1],
                        xReg[i][2],
                        xReg[i][3],
                        wReg[currentReg][j][0],
                        wReg[currentReg][j][1]
                    );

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


// Configuration Launcher
template<typename Config>
at::Tensor launchConfig(
    const at::Tensor& X,
    const at::Tensor& W
)
{
    constexpr int BM = Config::BM;
    constexpr int BN = Config::BN;

    const int64_t M = X.size(0);
    const int64_t N = W.size(0);
    const int64_t K = X.size(1);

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

    const auto* XPtr =
        reinterpret_cast<const __half*>(
            X.data_ptr<at::Half>()
        );

    const auto* WPtr =
        reinterpret_cast<const __half*>(
            W.data_ptr<at::Half>()
        );

    auto* YPtr =
        reinterpret_cast<__half*>(
            Y.data_ptr<at::Half>()
        );

    const bool xAligned =
        K % VEC == 0 &&
        reinterpret_cast<std::uintptr_t>(
            XPtr
        ) % 16 == 0;

    const bool wAligned =
        K % VEC == 0 &&
        reinterpret_cast<std::uintptr_t>(
            WPtr
        ) % 16 == 0;

    const dim3 block(Config::THREADS);

    const dim3 grid(
        (N + BN - 1) / BN,
        (M + BM - 1) / BM
    );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            X.get_device()
        ).stream();

    gemmFinalKernel<Config>
        <<<grid, block, 0, stream>>>(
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


// Split-K Reduction Kernel
constexpr int REDUCE_BLOCK_SIZE = 256;

__global__ void splitKReduceKernel(
    const float* __restrict__ partial,
    __half* __restrict__ Y,
    int64_t elements,
    int splitCount
)
{
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) *
        blockDim.x + threadIdx.x;

    const int64_t stride =
        static_cast<int64_t>(gridDim.x) *
        blockDim.x;

    for (int64_t i = tid;
         i < elements;
         i += stride)
    {
        float sum = 0.0f;

        for (int split = 0;
             split < splitCount;
             ++split)
        {
            sum += partial[
                static_cast<int64_t>(split) *
                elements + i
            ];
        }

        Y[i] = __float2half_rn(sum);
    }
}


// Split-K Configuration Launcher
template<typename Config>
at::Tensor launchSplitConfig(
    const at::Tensor& X,
    const at::Tensor& W,
    int requestedSplits
)
{
    constexpr int BM = Config::BM;
    constexpr int BN = Config::BN;
    constexpr int BK = Config::BK;

    const int64_t M = X.size(0);
    const int64_t N = W.size(0);
    const int64_t K = X.size(1);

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

    const int totalPhases =
        (K - 1) / BK + 1;

    // Prevent empty K partitions
    const int splitCount =
        requestedSplits < totalPhases
        ? requestedSplits
        : totalPhases;

    if (splitCount == 1)
        return launchConfig<Config>(X, W);

    auto Y = at::empty(
        {M, N},
        X.options()
    );

    auto partial = at::empty(
        {splitCount, M, N},
        X.options().dtype(at::kFloat)
    );

    const auto* XPtr =
        reinterpret_cast<const __half*>(
            X.data_ptr<at::Half>()
        );

    const auto* WPtr =
        reinterpret_cast<const __half*>(
            W.data_ptr<at::Half>()
        );

    auto* YPtr =
        reinterpret_cast<__half*>(
            Y.data_ptr<at::Half>()
        );

    float* partialPtr =
        partial.data_ptr<float>();

    const bool xAligned =
        K % VEC == 0 &&
        reinterpret_cast<std::uintptr_t>(
            XPtr
        ) % 16 == 0;

    const bool wAligned =
        K % VEC == 0 &&
        reinterpret_cast<std::uintptr_t>(
            WPtr
        ) % 16 == 0;

    const dim3 block(Config::THREADS);

    const dim3 grid(
        (N + BN - 1) / BN,
        (M + BM - 1) / BM,
        splitCount
    );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            X.get_device()
        ).stream();


    // Stage 1: Parallel GEMM
    gemmFinalKernel<Config, true>
        <<<grid, block, 0, stream>>>(
            XPtr,
            WPtr,
            partialPtr,
            static_cast<int>(M),
            static_cast<int>(N),
            static_cast<int>(K),
            xAligned,
            wAligned
        );

    C10_CUDA_KERNEL_LAUNCH_CHECK();


    // Stage 2: Split-K Reduction
    const int64_t elements = M * N;

    const int64_t requiredBlocks =
        (elements - 1) / REDUCE_BLOCK_SIZE + 1;

    const int reduceBlocks =
        requiredBlocks < 65535
        ? static_cast<int>(requiredBlocks)
        : 65535;

    splitKReduceKernel
        <<<reduceBlocks,
           REDUCE_BLOCK_SIZE,
           0,
           stream>>>(
            partialPtr,
            YPtr,
            elements,
            splitCount
        );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return Y;
}

} // namespace


// Config ID, BM, BN, BK, Warp M, Warp N
#define GEMM_CONFIGS(F)                 \
    F( 0, 128, 128, 32, 64, 32)       \
    F( 1,  16,  32, 32, 16, 16)       \
    F( 2,  16,  32, 32, 16, 32)       \
    F( 3,  16,  64, 32, 16, 16)       \
    F( 4,  16,  64, 32, 16, 32)       \
    F( 5,  16, 128, 32, 16, 32)       \
    F( 6,  32,  32, 32, 16, 16)       \
    F( 7,  32,  32, 32, 32, 16)       \
    F( 8,  32,  32, 32, 32, 32)       \
    F( 9,  32,  64, 32, 16, 16)       \
    F(10,  32,  64, 32, 16, 32)       \
    F(11,  32,  64, 32, 32, 16)       \
    F(12,  32,  64, 32, 32, 32)       \
    F(13,  32, 128, 32, 32, 32)       \
    F(14,  32, 128, 32, 32, 64)       \
    F(15,  64,  32, 32, 16, 32)       \
    F(16,  64,  32, 32, 32, 32)       \
    F(17,  64,  64, 32, 16, 32)       \
    F(18,  64,  64, 32, 32, 32)       \
    F(19,  64,  64, 32, 64, 32)       \
    F(20,  64, 128, 32, 32, 32)       \
    F(21,  64, 128, 32, 64, 32)       \
    F(22,  64, 128, 32, 32, 64)       \
    F(23, 128,  64, 32, 32, 32)       \
    F(24, 128, 128, 32, 32, 32)       \
    F(25, 128, 128, 32, 64, 64)       \
    F(26, 128, 256, 32, 64, 32)       \
    F(27,  16,  32, 64, 16, 16)       \
    F(28,  16,  64, 64, 16, 32)       \
    F(29,  32,  32, 64, 32, 16)       \
    F(30,  32,  64, 64, 16, 32)       \
    F(31,  32,  64, 64, 32, 32)       \
    F(32,  32, 128, 64, 32, 32)       \
    F(33,  64,  64, 64, 32, 32)       \
    F(34,  64, 128, 64, 64, 32)       \
    F(35, 128,  64, 64, 64, 32)


// Export Configuration List
std::vector<std::vector<int64_t>> gemmConfigs()
{
    return {
        #define CONFIG_ROW(ID, BM, BN, BK, TM, TN) \
            {ID, BM, BN, BK, TM, TN},

        GEMM_CONFIGS(CONFIG_ROW)

        #undef CONFIG_ROW
    };
}


// Configurable GEMM Interface
at::Tensor gemmTune(
    at::Tensor X,
    at::Tensor W,
    int64_t configId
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

    TORCH_CHECK(
        X.size(1) == W.size(1),
        "X and W shape mismatch"
    );

    const c10::cuda::CUDAGuard deviceGuard(
        X.device()
    );

    switch (configId)
    {
        #define CONFIG_CASE(ID, BM, BN, BK, TM, TN) \
            case ID: \
                return launchConfig< \
                    TileConfig<BM, BN, BK, TM, TN> \
                >(X, W);

        GEMM_CONFIGS(CONFIG_CASE)

        #undef CONFIG_CASE

        default:
            TORCH_CHECK(
                false,
                "Invalid GEMM configuration: ",
                configId
            );
    }

    return at::Tensor();
}

#undef GEMM_CONFIGS


// Configurable Split-K GEMM Interface
at::Tensor gemmSplitTune(
    at::Tensor X,
    at::Tensor W,
    int64_t configId,
    int64_t splitK
)
{
    TORCH_CHECK(
        splitK == 1 ||
        splitK == 2 ||
        splitK == 4 ||
        splitK == 8 ||
        splitK == 16,
        "Split-K must be 1, 2, 4, 8 or 16"
    );

    // Preserve the original single-kernel path
    if (splitK == 1)
        return gemmTune(X, W, configId);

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

    TORCH_CHECK(
        X.size(1) == W.size(1),
        "X and W shape mismatch"
    );

    const c10::cuda::CUDAGuard deviceGuard(
        X.device()
    );

    const int splits =
        static_cast<int>(splitK);

    switch (configId)
    {
        case 27:
            return launchSplitConfig<
                TileConfig<16, 32, 64, 16, 16>
            >(X, W, splits);

        case 28:
            return launchSplitConfig<
                TileConfig<16, 64, 64, 16, 32>
            >(X, W, splits);

        case 30:
            return launchSplitConfig<
                TileConfig<32, 64, 64, 16, 32>
            >(X, W, splits);

        default:
            TORCH_CHECK(
                false,
                "Split-K supports Config 27, 28 and 30"
            );
    }

    return at::Tensor();
}

namespace
{

struct GemmDispatchEntry
{
    int64_t M;
    int64_t N;
    int64_t K;

    int configId;
    int splitK;
};

constexpr GemmDispatchEntry DISPATCH_TABLE[] = {
    {1, 128, 896, 27, 1},
    {16, 128, 896, 27, 8},
    {37, 128, 896, 27, 8},
    {64, 128, 896, 27, 8},
    {128, 128, 896, 30, 8},
    {256, 128, 896, 27, 1},
    {512, 128, 896, 27, 1},
    {1024, 128, 896, 30, 1},
    {1, 896, 896, 27, 1},
    {16, 896, 896, 27, 8},
    {37, 896, 896, 27, 4},
    {64, 896, 896, 30, 4},
    {128, 896, 896, 30, 4},
    {256, 896, 896, 30, 1},
    {512, 896, 896, 33, 1},
    {1024, 896, 896, 34, 1},
    {1, 896, 4864, 27, 1},
    {16, 896, 4864, 28, 16},
    {37, 896, 4864, 30, 8},
    {64, 896, 4864, 30, 8},
    {128, 896, 4864, 30, 4},
    {256, 896, 4864, 30, 1},
    {512, 896, 4864, 30, 1},
    {1024, 896, 4864, 35, 1},
    {1, 4864, 896, 27, 1},
    {16, 4864, 896, 27, 1},
    {37, 4864, 896, 28, 1},
    {64, 4864, 896, 30, 1},
    {128, 4864, 896, 33, 1},
    {256, 4864, 896, 33, 1},
    {512, 4864, 896, 33, 1},
    {1024, 4864, 896, 21, 1},
    {1, 151936, 896, 28, 1},
    {37, 151936, 896, 33, 1},
    {128, 151936, 896, 35, 1},
};


struct GemmDispatchConfig
{
    int configId;
    int splitK;
};


GemmDispatchConfig selectGemmConfig(
    int64_t M,
    int64_t N,
    int64_t K
)
{
    const GemmDispatchEntry* best = nullptr;

    int64_t bestDistance =
        std::numeric_limits<int64_t>::max();

    for (const auto& entry : DISPATCH_TABLE)
    {
        if (entry.N != N || entry.K != K)
            continue;

        // Exact shape
        if (entry.M == M)
        {
            return {
                entry.configId,
                entry.splitK
            };
        }

        // Nearest measured M
        const int64_t distance =
            M >= entry.M
            ? M - entry.M
            : entry.M - M;

        if (best == nullptr ||
            distance < bestDistance ||
            (distance == bestDistance &&
             entry.M < best->M))
        {
            best = &entry;
            bestDistance = distance;
        }
    }

    if (best != nullptr)
    {
        return {
            best->configId,
            best->splitK
        };
    }

    // Untuned shape fallback
    if (M <= 16)
        return {27, 1};

    if (M <= 64)
        return {30, 1};

    if (M <= 256)
        return {33, 1};

    return {0, 1};
}

} // namespace


// Query Final Dispatch Configuration
std::vector<int64_t> gemmFinalConfig(
    int64_t M,
    int64_t N,
    int64_t K
)
{
    TORCH_CHECK(
        M >= 0 && N >= 0 && K >= 0,
        "Matrix dimensions must be non-negative"
    );

    const auto config =
        selectGemmConfig(M, N, K);

    return {
        config.configId,
        config.splitK
    };
}


// Final Automatic GEMM Interface
at::Tensor gemmFinal(
    at::Tensor X,
    at::Tensor W
)
{
    TORCH_CHECK(
        X.dim() == 2 && W.dim() == 2,
        "Expected X[M,K] and W[N,K]"
    );

    const int64_t M = X.size(0);
    const int64_t N = W.size(0);
    const int64_t K = X.size(1);

    const auto config =
        selectGemmConfig(M, N, K);

    return gemmSplitTune(
        X,
        W,
        config.configId,
        config.splitK
    );
}
