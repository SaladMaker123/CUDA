#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <mma.h>

#include <cstdint>
#include <cmath>
#include <limits>

namespace wmma = nvcuda::wmma;

// Attention分块参数
constexpr int HEAD_DIM = 64;
constexpr int Q_TILE = 64;
constexpr int KV_TILE = 32;

// WMMA分块参数
constexpr int WM = 16;
constexpr int WN = 16;
constexpr int WK = 16;

// 线程组织参数
constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int BLOCK_SIZE =
    WARPS_PER_BLOCK * WARP_SIZE;

// 每个Warp固定负责16行Q
constexpr int WARP_Q_ROWS = 16;

// 每8个线程负责一行
constexpr int GROUP_THREADS = 8;

constexpr int ROW_GROUPS =
    WARP_SIZE / GROUP_THREADS;

constexpr int ROWS_PER_THREAD =
    WARP_Q_ROWS / ROW_GROUPS;

constexpr int SCORES_PER_THREAD =
    KV_TILE / GROUP_THREADS;

constexpr int COLS_PER_THREAD =
    HEAD_DIM / GROUP_THREADS;

// 共享内存物理行跨度
constexpr int SMEM_HEAD_STRIDE = HEAD_DIM + 8;
constexpr int SMEM_P_STRIDE = KV_TILE + 8;
constexpr int SMEM_TILE_STRIDE = KV_TILE + 8;

// 向量化搬运参数
constexpr int VECTOR_SIZE = 8;

constexpr int VECTORS_PER_ROW =
    HEAD_DIM / VECTOR_SIZE;

// 双缓冲数量
constexpr int BUFFER_COUNT = 2;

static_assert(
    Q_TILE == WARPS_PER_BLOCK * WARP_Q_ROWS
);

static_assert(KV_TILE == 32);
static_assert(HEAD_DIM == 64);


// 8线程子组最大值归约
static __device__ __forceinline__
float groupReduceMax(float value)
{
    #pragma unroll
    for(int offset = GROUP_THREADS / 2;
        offset > 0;
        offset /= 2)
    {
        value = fmaxf(
            value,
            __shfl_xor_sync(
                0xffffffff,
                value,
                offset,
                GROUP_THREADS
            )
        );
    }

    return value;
}


// 8线程子组求和归约
static __device__ __forceinline__
float groupReduceSum(float value)
{
    #pragma unroll
    for(int offset = GROUP_THREADS / 2;
        offset > 0;
        offset /= 2)
    {
        value += __shfl_xor_sync(
            0xffffffff,
            value,
            offset,
            GROUP_THREADS
        );
    }

    return value;
}


// 同步搬运8个FP16元素
static __device__ __forceinline__
void copyVector8(
    const __half* src,
    __half* dst,
    bool vectorized
)
{
    if(vectorized)
    {
        const uint4 value =
            *reinterpret_cast<const uint4*>(src);

        *reinterpret_cast<uint4*>(dst) = value;
    }
    else
    {
        #pragma unroll
        for(int i = 0; i < VECTOR_SIZE; i++)
        {
            dst[i] = src[i];
        }
    }
}


// 清零8个FP16元素
static __device__ __forceinline__
void clearVector8(__half* dst)
{
    *reinterpret_cast<uint4*>(dst) =
        make_uint4(0, 0, 0, 0);
}


// 异步搬运8个FP16元素
static __device__ __forceinline__
void copyVector8Async(
    const __half* src,
    __half* dst
)
{
    const uint32_t sharedAddress =
        static_cast<uint32_t>(
            __cvta_generic_to_shared(dst)
        );

    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(sharedAddress), "l"(src)
        : "memory"
    );
}


// 提交异步搬运任务
static __device__ __forceinline__
void commitAsyncGroup()
{
    asm volatile(
        "cp.async.commit_group;\n"
        :
        :
        : "memory"
    );
}


// 等待异步搬运任务完成
static __device__ __forceinline__
void waitAsyncGroup()
{
    asm volatile(
        "cp.async.wait_group 0;\n"
        :
        :
        : "memory"
    );
}


// 协作加载一个KV Tile
static __device__ __forceinline__
void prefetchKVTile(
    const __half* K,
    const __half* V,
    __half (*sK)[SMEM_HEAD_STRIDE],
    __half (*sV)[SMEM_HEAD_STRIDE],
    int tid,
    int64_t kvOffset,
    int64_t tileStart,
    int64_t blockKVEnd,
    bool vectorizedKV
)
{
    for(int i = tid;
        i < KV_TILE * VECTORS_PER_ROW;
        i += BLOCK_SIZE)
    {
        const int row =
            i / VECTORS_PER_ROW;

        const int col =
            (i % VECTORS_PER_ROW)
            * VECTOR_SIZE;

        const int64_t loadRow =
            tileStart + row;

        if(loadRow < blockKVEnd)
        {
            const int64_t offset =
                kvOffset
                + loadRow * HEAD_DIM
                + col;

            if(vectorizedKV)
            {
                copyVector8Async(
                    K + offset,
                    &sK[row][col]
                );

                copyVector8Async(
                    V + offset,
                    &sV[row][col]
                );
            }
            else
            {
                copyVector8(
                    K + offset,
                    &sK[row][col],
                    false
                );

                copyVector8(
                    V + offset,
                    &sV[row][col],
                    false
                );
            }
        }
        else
        {
            clearVector8(&sK[row][col]);
            clearVector8(&sV[row][col]);
        }
    }

    if(vectorizedKV)
    {
        commitAsyncGroup();
    }
}


// V7：Sliced-Q与异步双缓冲
__global__ void prefillAttentionV7Kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ O,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S,
    int64_t GROUP_SIZE,
    int64_t qTileCount,
    float scale,
    bool causal,
    bool vectorizedQ,
    bool vectorizedKV
)
{
    // 整个Block的Q Tile
    __shared__ __align__(32)
        __half sQ[Q_TILE][SMEM_HEAD_STRIDE];

    // 所有Warp共享KV双缓冲
    __shared__ __align__(32)
        __half sK[BUFFER_COUNT]
                 [KV_TILE]
                 [SMEM_HEAD_STRIDE];

    __shared__ __align__(32)
        __half sV[BUFFER_COUNT]
                 [KV_TILE]
                 [SMEM_HEAD_STRIDE];

    // 每个Warp独立的指数权重矩阵
    __shared__ __align__(32)
        __half sP[WARPS_PER_BLOCK]
                 [WARP_Q_ROWS]
                 [SMEM_P_STRIDE];

    // 每个Warp独立的临时计算矩阵
    __shared__ __align__(32)
        float sTile[WARPS_PER_BLOCK]
                   [WARP_Q_ROWS]
                   [SMEM_TILE_STRIDE];

    // 线程与Warp编号
    const int tid = threadIdx.x;

    const int warpId =
        tid / WARP_SIZE;

    const int laneId =
        tid % WARP_SIZE;

    // 每个Warp固定负责16行Q
    const int warpQStart =
        warpId * WARP_Q_ROWS;

    // 将一个Warp划分为4个8线程子组
    const int rowGroup =
        laneId / GROUP_THREADS;

    const int groupLane =
        laneId % GROUP_THREADS;

    // Block映射
    const int64_t blockId = blockIdx.x;

    const int64_t qTileId =
        blockId % qTileCount;

    const int64_t qHead =
        (blockId / qTileCount) % H_Q;

    const int64_t batch =
        blockId / (H_Q * qTileCount);

    const int64_t qStart =
        qTileId * Q_TILE;

    const int64_t kvHead =
        qHead / GROUP_SIZE;

    // 全局内存Head偏移量
    const int64_t qHeadOffset =
        (batch * H_Q + qHead)
        * S * HEAD_DIM;

    const int64_t kvOffset =
        (batch * H_KV + kvHead)
        * S * HEAD_DIM;

    // 当前Block的有效KV范围
    const int64_t qEnd =
        (qStart + Q_TILE < S)
        ? qStart + Q_TILE
        : S;

    const int64_t blockKVEnd =
        causal ? qEnd : S;

    // 协作加载完整Q Tile
    for(int i = tid;
        i < Q_TILE * VECTORS_PER_ROW;
        i += BLOCK_SIZE)
    {
        const int row =
            i / VECTORS_PER_ROW;

        const int col =
            (i % VECTORS_PER_ROW)
            * VECTOR_SIZE;

        const int64_t loadRow =
            qStart + row;

        if(loadRow < S)
        {
            const int64_t offset =
                qHeadOffset
                + loadRow * HEAD_DIM
                + col;

            copyVector8(
                Q + offset,
                &sQ[row][col],
                vectorizedQ
            );
        }
        else
        {
            clearVector8(&sQ[row][col]);
        }
    }

    // 每个线程负责4行Q的Softmax状态
    float m[ROWS_PER_THREAD];
    float l[ROWS_PER_THREAD];

    #pragma unroll
    for(int r = 0;
        r < ROWS_PER_THREAD;
        r++)
    {
        m[r] = -CUDART_INF_F;
        l[r] = 0.0f;
    }

    // 每个线程负责4行、每行8个输出
    float acc[ROWS_PER_THREAD]
             [COLS_PER_THREAD] = {};

    // 当前KV缓冲区
    int currentBuffer = 0;

    // 预加载第一个KV Tile
    prefetchKVTile(
        K,
        V,
        sK[currentBuffer],
        sV[currentBuffer],
        tid,
        kvOffset,
        0,
        blockKVEnd,
        vectorizedKV
    );

    if(vectorizedKV)
    {
        waitAsyncGroup();
    }

    __syncthreads();

    // KV Tile主循环
    for(int64_t tileStart = 0;
        tileStart < blockKVEnd;
        tileStart += KV_TILE)
    {
        const int nextBuffer =
            1 - currentBuffer;

        const int64_t nextTileStart =
            tileStart + KV_TILE;

        const bool hasNextTile =
            nextTileStart < blockKVEnd;

        // 提前加载下一轮KV数据
        if(hasNextTile)
        {
            prefetchKVTile(
                K,
                V,
                sK[nextBuffer],
                sV[nextBuffer],
                tid,
                kvOffset,
                nextTileStart,
                blockKVEnd,
                vectorizedKV
            );
        }

        // 第一阶段：每个Warp独立计算QK转置
        {
            wmma::fragment<
                wmma::matrix_a,
                WM, WN, WK,
                __half,
                wmma::row_major
            > qFrag;

            wmma::fragment<
                wmma::matrix_b,
                WM, WN, WK,
                __half,
                wmma::col_major
            > kFrag0, kFrag1;

            // 每个Warp负责16×32的Score
            wmma::fragment<
                wmma::accumulator,
                WM, WN, WK,
                float
            > scoreFrag0, scoreFrag1;

            wmma::fill_fragment(
                scoreFrag0, 0.0f
            );

            wmma::fill_fragment(
                scoreFrag1, 0.0f
            );

            #pragma unroll
            for(int d = 0;
                d < HEAD_DIM;
                d += WK)
            {
                // 同一Q Fragment复用两次
                wmma::load_matrix_sync(
                    qFrag,
                    &sQ[warpQStart][d],
                    SMEM_HEAD_STRIDE
                );

                wmma::load_matrix_sync(
                    kFrag0,
                    &sK[currentBuffer][0][d],
                    SMEM_HEAD_STRIDE
                );

                wmma::load_matrix_sync(
                    kFrag1,
                    &sK[currentBuffer][WN][d],
                    SMEM_HEAD_STRIDE
                );

                wmma::mma_sync(
                    scoreFrag0,
                    qFrag,
                    kFrag0,
                    scoreFrag0
                );

                wmma::mma_sync(
                    scoreFrag1,
                    qFrag,
                    kFrag1,
                    scoreFrag1
                );
            }

            // 写入当前Warp私有的Score区域
            wmma::store_matrix_sync(
                &sTile[warpId][0][0],
                scoreFrag0,
                SMEM_TILE_STRIDE,
                wmma::mem_row_major
            );

            wmma::store_matrix_sync(
                &sTile[warpId][0][WN],
                scoreFrag1,
                SMEM_TILE_STRIDE,
                wmma::mem_row_major
            );
        }

        // 只需要Warp内部同步
        __syncwarp();

        // 第二阶段：Warp内部逐行Online Softmax
        float alpha[ROWS_PER_THREAD];

        #pragma unroll
        for(int r = 0;
            r < ROWS_PER_THREAD;
            r++)
        {
            // 当前线程组负责的Warp局部行
            const int row =
                rowGroup + r * ROW_GROUPS;

            const int64_t qRow =
                qStart + warpQStart + row;

            const bool qValid =
                qRow < S;

            const int64_t rowKVEnd =
                qValid
                ? (causal ? qRow + 1 : S)
                : 0;

            // 每个线程负责4个Score
            float scores[SCORES_PER_THREAD];

            float localMax =
                -CUDART_INF_F;

            #pragma unroll
            for(int c = 0;
                c < SCORES_PER_THREAD;
                c++)
            {
                const int col =
                    groupLane
                    + c * GROUP_THREADS;

                const int64_t kvRow =
                    tileStart + col;

                float score =
                    -CUDART_INF_F;

                if(kvRow < rowKVEnd)
                {
                    score =
                        sTile[warpId][row][col]
                        * scale;
                }

                scores[c] = score;

                localMax =
                    fmaxf(localMax, score);
            }

            // 8个线程共同完成一行最大值归约
            const float tileMax =
                groupReduceMax(localMax);

            const float mOld = m[r];

            const float mNew =
                fmaxf(mOld, tileMax);

            const bool hasValidKV =
                rowKVEnd > tileStart;

            // 修正历史累加结果
            alpha[r] =
                hasValidKV
                ? expf(mOld - mNew)
                : 1.0f;

            float localSum = 0.0f;

            // 计算当前Tile指数权重
            #pragma unroll
            for(int c = 0;
                c < SCORES_PER_THREAD;
                c++)
            {
                const int col =
                    groupLane
                    + c * GROUP_THREADS;

                const int64_t kvRow =
                    tileStart + col;

                float weight = 0.0f;

                if(kvRow < rowKVEnd)
                {
                    weight =
                        expf(scores[c] - mNew);
                }

                // FP16权重供Tensor Core使用
                sP[warpId][row][col] =
                    __float2half_rn(weight);

                localSum += weight;
            }

            // 8个线程完成一行求和归约
            const float tileSum =
                groupReduceSum(localSum);

            // 状态直接保存在寄存器
            m[r] = mNew;

            l[r] =
                alpha[r] * l[r]
                + tileSum;
        }

        // 保证权重写入完成
        __syncwarp();

        // 第三阶段：每个Warp独立计算PV
        // 输出16×64，分成两个16×32区域
        #pragma unroll
        for(int outputBase = 0;
            outputBase < HEAD_DIM;
            outputBase += KV_TILE)
        {
            wmma::fragment<
                wmma::matrix_a,
                WM, WN, WK,
                __half,
                wmma::row_major
            > pFrag;

            wmma::fragment<
                wmma::matrix_b,
                WM, WN, WK,
                __half,
                wmma::row_major
            > vFrag0, vFrag1;

            wmma::fragment<
                wmma::accumulator,
                WM, WN, WK,
                float
            > pvFrag0, pvFrag1;

            wmma::fill_fragment(
                pvFrag0, 0.0f
            );

            wmma::fill_fragment(
                pvFrag1, 0.0f
            );

            #pragma unroll
            for(int j = 0;
                j < KV_TILE;
                j += WK)
            {
                // 同一P Fragment复用两次
                wmma::load_matrix_sync(
                    pFrag,
                    &sP[warpId][0][j],
                    SMEM_P_STRIDE
                );

                wmma::load_matrix_sync(
                    vFrag0,
                    &sV[currentBuffer][j][outputBase],
                    SMEM_HEAD_STRIDE
                );

                wmma::load_matrix_sync(
                    vFrag1,
                    &sV[currentBuffer][j]
                       [outputBase + WN],
                    SMEM_HEAD_STRIDE
                );

                wmma::mma_sync(
                    pvFrag0,
                    pFrag,
                    vFrag0,
                    pvFrag0
                );

                wmma::mma_sync(
                    pvFrag1,
                    pFrag,
                    vFrag1,
                    pvFrag1
                );
            }

            // 复用当前Warp的临时计算矩阵
            wmma::store_matrix_sync(
                &sTile[warpId][0][0],
                pvFrag0,
                SMEM_TILE_STRIDE,
                wmma::mem_row_major
            );

            wmma::store_matrix_sync(
                &sTile[warpId][0][WN],
                pvFrag1,
                SMEM_TILE_STRIDE,
                wmma::mem_row_major
            );

            __syncwarp();

            // 第四阶段：更新历史输出
            #pragma unroll
            for(int r = 0;
                r < ROWS_PER_THREAD;
                r++)
            {
                const int row =
                    rowGroup
                    + r * ROW_GROUPS;

                #pragma unroll
                for(int c = 0;
                    c < SCORES_PER_THREAD;
                    c++)
                {
                    const int col =
                        groupLane
                        + c * GROUP_THREADS;

                    const int accCol =
                        outputBase / GROUP_THREADS
                        + c;

                    const float value =
                        sTile[warpId][row][col];

                    acc[r][accCol] =
                        fmaf(
                            alpha[r],
                            acc[r][accCol],
                            value
                        );
                }
            }

            // 确保所有线程读取完成
            // 防止下一次PV覆盖当前结果
            __syncwarp();
        }

        // 等待下一轮异步搬运完成
        if(hasNextTile && vectorizedKV)
        {
            waitAsyncGroup();
        }

        // 主循环唯一一次Block级同步
        // 保证KV数据可见及当前缓冲区使用结束
        __syncthreads();

        // 交换KV缓冲区
        currentBuffer = nextBuffer;
    }

    // 最终归一化与结果写回
    #pragma unroll
    for(int r = 0;
        r < ROWS_PER_THREAD;
        r++)
    {
        const int row =
            rowGroup + r * ROW_GROUPS;

        const int64_t qRow =
            qStart + warpQStart + row;

        if(qRow < S)
        {
            #pragma unroll
            for(int c = 0;
                c < COLS_PER_THREAD;
                c++)
            {
                const int col =
                    groupLane
                    + c * GROUP_THREADS;

                const int64_t offset =
                    qHeadOffset
                    + qRow * HEAD_DIM
                    + col;

                O[offset] =
                    __float2half_rn(
                        acc[r][c] / l[r]
                    );
            }
        }
    }
}


// PyTorch算子接口
at::Tensor prefillAttentionV7(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    bool causal
)
{
    // 检查设备
    TORCH_CHECK(
        Q.is_cuda() &&
        K.is_cuda() &&
        V.is_cuda(),
        "Q, K and V must be CUDA tensors"
    );

    TORCH_CHECK(
        Q.device() == K.device() &&
        Q.device() == V.device(),
        "Q, K and V must be on the same device"
    );

    // 检查数据类型
    TORCH_CHECK(
        Q.scalar_type() == at::kHalf &&
        K.scalar_type() == at::kHalf &&
        V.scalar_type() == at::kHalf,
        "Q, K and V must be FP16"
    );

    // 检查维度
    TORCH_CHECK(
        Q.dim() == 4 &&
        K.dim() == 4 &&
        V.dim() == 4,
        "Q, K and V must be 4D tensors"
    );

    // 检查内存连续性
    TORCH_CHECK(
        Q.is_contiguous() &&
        K.is_contiguous() &&
        V.is_contiguous(),
        "Q, K and V must be contiguous"
    );

    // 获取张量维度
    const int64_t B = Q.size(0);
    const int64_t H_Q = Q.size(1);
    const int64_t S = Q.size(2);
    const int64_t D = Q.size(3);
    const int64_t H_KV = K.size(1);

    TORCH_CHECK(
        B > 0 &&
        H_Q > 0 &&
        H_KV > 0 &&
        S > 0,
        "Invalid tensor dimensions"
    );

    TORCH_CHECK(
        D == HEAD_DIM,
        "Head dimension must be 64"
    );

    TORCH_CHECK(
        K.size(0) == B &&
        K.size(2) == S &&
        K.size(3) == D,
        "Invalid K shape"
    );

    TORCH_CHECK(
        V.sizes() == K.sizes(),
        "K and V must have the same shape"
    );

    TORCH_CHECK(
        H_Q % H_KV == 0,
        "H_Q must be divisible by H_KV"
    );

    // 计算GQA分组大小
    const int64_t GROUP_SIZE =
        H_Q / H_KV;

    // 计算每个Q Head的Tile数量
    const int64_t qTileCount =
        (S - 1) / Q_TILE + 1;

    TORCH_CHECK(
        B <= std::numeric_limits<int>::max()
             / H_Q / qTileCount,
        "Grid size overflow"
    );

    const int64_t gridSize =
        B * H_Q * qTileCount;

    // 设置当前CUDA设备
    const c10::cuda::CUDAGuard deviceGuard(
        Q.device()
    );

    // 创建输出张量
    at::Tensor O = at::empty_like(Q);

    // 获取CUDA指针
    const __half* qPtr =
        reinterpret_cast<const __half*>(
            Q.data_ptr<at::Half>()
        );

    const __half* kPtr =
        reinterpret_cast<const __half*>(
            K.data_ptr<at::Half>()
        );

    const __half* vPtr =
        reinterpret_cast<const __half*>(
            V.data_ptr<at::Half>()
        );

    __half* oPtr =
        reinterpret_cast<__half*>(
            O.data_ptr<at::Half>()
        );

    // 检查128-bit地址对齐
    const bool vectorizedQ =
        reinterpret_cast<std::uintptr_t>(
            qPtr
        ) % 16 == 0;

    const bool vectorizedKV =
        reinterpret_cast<std::uintptr_t>(
            kPtr
        ) % 16 == 0
        &&
        reinterpret_cast<std::uintptr_t>(
            vPtr
        ) % 16 == 0;

    // Attention缩放系数
    const float scale =
        1.0f / std::sqrt(
            static_cast<float>(D)
        );

    // 获取当前CUDA Stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            Q.get_device()
        ).stream();

    // 启动Kernel
    prefillAttentionV7Kernel<<<
        static_cast<unsigned int>(gridSize),
        BLOCK_SIZE,
        0,
        stream
    >>>(
        qPtr,
        kPtr,
        vPtr,
        oPtr,
        H_Q,
        H_KV,
        S,
        GROUP_SIZE,
        qTileCount,
        scale,
        causal,
        vectorizedQ,
        vectorizedKV
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return O;
}