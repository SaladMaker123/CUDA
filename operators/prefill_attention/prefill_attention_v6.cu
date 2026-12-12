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

// Attention 分块参数
constexpr int HEAD_DIM = 64;
constexpr int Q_TILE = 16;
constexpr int KV_TILE = 64;

// 共享内存物理行跨度
constexpr int SMEM_HEAD_STRIDE = HEAD_DIM + 8;
constexpr int SMEM_P_STRIDE = KV_TILE + 8;

// WMMA 矩阵分块参数
constexpr int WM = 16;
constexpr int WN = 16;
constexpr int WK = 16;

// 线程组织参数
constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int BLOCK_SIZE =
    WARPS_PER_BLOCK * WARP_SIZE;

// 向量化搬运参数
constexpr int VECTOR_SIZE = 8;
constexpr int VECTORS_PER_ROW =
    HEAD_DIM / VECTOR_SIZE;

// 双缓冲数量
constexpr int BUFFER_COUNT = 2;

// 每个线程负责的输出元素数量
constexpr int OUTPUTS_PER_THREAD =
    Q_TILE * HEAD_DIM / BLOCK_SIZE;


// Warp 最大值归约
static __device__ __forceinline__
float warpReduceMax(float value)
{
    for(int offset = WARP_SIZE / 2;
        offset > 0;
        offset /= 2)
    {
        value = fmaxf(
            value,
            __shfl_down_sync(
                0xffffffff, value, offset
            )
        );
    }

    return value;
}


// Warp 求和归约
static __device__ __forceinline__
float warpReduceSum(float value)
{
    for(int offset = WARP_SIZE / 2;
        offset > 0;
        offset /= 2)
    {
        value += __shfl_down_sync(
            0xffffffff, value, offset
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


// 提交当前线程的异步搬运任务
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


// 等待当前线程的异步搬运任务全部完成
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
                // 非对齐地址退回同步标量搬运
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
            // 无效KV行直接清零
            clearVector8(&sK[row][col]);
            clearVector8(&sV[row][col]);
        }
    }

    if(vectorizedKV)
    {
        commitAsyncGroup();
    }
}


// V6：Tensor Core与异步双缓冲
__global__ void prefillAttentionV6Kernel(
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
    // Q只需要加载一次
    __shared__ __align__(32)
        __half sQ[Q_TILE][SMEM_HEAD_STRIDE];

    // K、V采用双缓冲
    __shared__ __align__(32)
        __half sK[BUFFER_COUNT]
                 [KV_TILE]
                 [SMEM_HEAD_STRIDE];

    __shared__ __align__(32)
        __half sV[BUFFER_COUNT]
                 [KV_TILE]
                 [SMEM_HEAD_STRIDE];

    // 第二次矩阵乘法的指数权重
    __shared__ __align__(32)
        __half sP[Q_TILE][SMEM_P_STRIDE];

    // 依次保存QK转置与PV计算结果
    __shared__ __align__(32)
        float sTile[Q_TILE][KV_TILE];

    // 每行独立的Online Softmax状态
    __shared__ float sM[Q_TILE];
    __shared__ float sL[Q_TILE];
    __shared__ float sAlpha[Q_TILE];

    // 线程与Warp映射
    const int tid = threadIdx.x;
    const int warpId = tid / WARP_SIZE;
    const int laneId = tid % WARP_SIZE;
    const int warpCol = warpId * WN;

    // Block与Q Tile映射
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

    // 确定当前Block的有效Q与KV范围
    const int64_t qEnd =
        (qStart + Q_TILE < S)
        ? qStart + Q_TILE
        : S;

    const int64_t blockKVEnd =
        causal ? qEnd : S;

    // 加载Q Tile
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

    // 初始化Online Softmax状态
    if(tid < Q_TILE)
    {
        sM[tid] = -CUDART_INF_F;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }

    // 初始化历史输出累加器
    float acc[OUTPUTS_PER_THREAD] = {};

    // 初始化当前缓冲区编号
    int currentBuffer = 0;

    // 流水线启动：预加载第一个KV Tile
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

    // 等待第一个KV Tile加载完成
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
        // 确定下一轮使用的缓冲区
        const int nextBuffer =
            1 - currentBuffer;

        const int64_t nextTileStart =
            tileStart + KV_TILE;

        const bool hasNextTile =
            nextTileStart < blockKVEnd;

        // 提前预加载下一轮KV Tile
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

        // 第一阶段：Tensor Core计算QK转置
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
            > kFrag;

            wmma::fragment<
                wmma::accumulator,
                WM, WN, WK,
                float
            > scoreFrag;

            wmma::fill_fragment(
                scoreFrag, 0.0f
            );

            #pragma unroll
            for(int d = 0;
                d < HEAD_DIM;
                d += WK)
            {
                wmma::load_matrix_sync(
                    qFrag,
                    &sQ[0][d],
                    SMEM_HEAD_STRIDE
                );

                wmma::load_matrix_sync(
                    kFrag,
                    &sK[currentBuffer][warpCol][d],
                    SMEM_HEAD_STRIDE
                );

                wmma::mma_sync(
                    scoreFrag,
                    qFrag,
                    kFrag,
                    scoreFrag
                );
            }

            wmma::store_matrix_sync(
                &sTile[0][warpCol],
                scoreFrag,
                KV_TILE,
                wmma::mem_row_major
            );
        }

        __syncthreads();

        // 第二阶段：逐行Online Softmax
        for(int row = warpId;
            row < Q_TILE;
            row += WARPS_PER_BLOCK)
        {
            const int64_t qRow =
                qStart + row;

            const bool qValid =
                qRow < S;

            const int64_t rowKVEnd =
                qValid
                ? (causal ? qRow + 1 : S)
                : 0;

            // 每个线程负责两个Score
            const int scoreCol0 = laneId;

            const int scoreCol1 =
                laneId + WARP_SIZE;

            const int64_t computeRow0 =
                tileStart + scoreCol0;

            const int64_t computeRow1 =
                tileStart + scoreCol1;

            const bool valid0 =
                computeRow0 < rowKVEnd;

            const bool valid1 =
                computeRow1 < rowKVEnd;

            float score0 = -CUDART_INF_F;
            float score1 = -CUDART_INF_F;

            if(valid0)
            {
                score0 =
                    sTile[row][scoreCol0]
                    * scale;
            }

            if(valid1)
            {
                score1 =
                    sTile[row][scoreCol1]
                    * scale;
            }

            // 当前Tile最大值归约
            const float localMax =
                fmaxf(score0, score1);

            const float warpMax =
                warpReduceMax(localMax);

            const float tileMax =
                __shfl_sync(
                    0xffffffff, warpMax, 0
                );

            // 读取历史最大值
            float mOld = -CUDART_INF_F;

            if(laneId == 0)
            {
                mOld = sM[row];
            }

            mOld = __shfl_sync(
                0xffffffff, mOld, 0
            );

            // 更新最大值
            const float mNew =
                fmaxf(mOld, tileMax);

            const bool hasValidKV =
                rowKVEnd > tileStart;

            // 计算历史修正系数
            const float alpha =
                hasValidKV
                ? expf(mOld - mNew)
                : 1.0f;

            // 计算未归一化指数权重
            float weight0 = 0.0f;
            float weight1 = 0.0f;

            if(valid0)
            {
                weight0 =
                    expf(score0 - mNew);
            }

            if(valid1)
            {
                weight1 =
                    expf(score1 - mNew);
            }

            // 转换为FP16供Tensor Core使用
            sP[row][scoreCol0] =
                __float2half_rn(weight0);

            sP[row][scoreCol1] =
                __float2half_rn(weight1);

            // 计算当前Tile指数权重和
            const float localSum =
                weight0 + weight1;

            const float warpSum =
                warpReduceSum(localSum);

            const float tileSum =
                __shfl_sync(
                    0xffffffff, warpSum, 0
                );

            // 更新当前行的Online Softmax状态
            if(laneId == 0)
            {
                sM[row] = mNew;

                sL[row] =
                    alpha * sL[row]
                    + tileSum;

                sAlpha[row] = alpha;
            }
        }

        __syncthreads();

        // 第三阶段：Tensor Core计算PV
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
            > vFrag;

            wmma::fragment<
                wmma::accumulator,
                WM, WN, WK,
                float
            > pvFrag;

            wmma::fill_fragment(
                pvFrag, 0.0f
            );

            #pragma unroll
            for(int j = 0;
                j < KV_TILE;
                j += WK)
            {
                wmma::load_matrix_sync(
                    pFrag,
                    &sP[0][j],
                    SMEM_P_STRIDE
                );

                wmma::load_matrix_sync(
                    vFrag,
                    &sV[currentBuffer][j][warpCol],
                    SMEM_HEAD_STRIDE
                );

                wmma::mma_sync(
                    pvFrag,
                    pFrag,
                    vFrag,
                    pvFrag
                );
            }

            // 覆盖原来的Score矩阵
            wmma::store_matrix_sync(
                &sTile[0][warpCol],
                pvFrag,
                HEAD_DIM,
                wmma::mem_row_major
            );
        }

        __syncthreads();

        // 第四阶段：更新历史输出
        #pragma unroll
        for(int e = 0;
            e < OUTPUTS_PER_THREAD;
            e++)
        {
            const int i =
                tid + e * BLOCK_SIZE;

            const int row =
                i / HEAD_DIM;

            const int col =
                i % HEAD_DIM;

            const float alpha =
                sAlpha[row];

            const float value =
                sTile[row][col];

            acc[e] =
                fmaf(alpha, acc[e], value);
        }

        // 等待下一轮KV异步搬运完成
        if(hasNextTile && vectorizedKV)
        {
            waitAsyncGroup();
        }

        // 保证下一轮KV数据可见
        // 同时保证当前缓冲区已使用完毕
        __syncthreads();

        // 交换双缓冲
        currentBuffer = nextBuffer;
    }

    // 最终归一化并写回全局内存
    #pragma unroll
    for(int e = 0;
        e < OUTPUTS_PER_THREAD;
        e++)
    {
        const int i =
            tid + e * BLOCK_SIZE;

        const int row =
            i / HEAD_DIM;

        const int col =
            i % HEAD_DIM;

        const int64_t qRow =
            qStart + row;

        if(qRow < S)
        {
            const int64_t offset =
                qHeadOffset
                + qRow * HEAD_DIM
                + col;

            O[offset] =
                __float2half_rn(
                    acc[e] / sL[row]
                );
        }
    }
}


// PyTorch算子接口
at::Tensor prefillAttentionV6(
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

    // 计算Attention缩放系数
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
    prefillAttentionV6Kernel<<<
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