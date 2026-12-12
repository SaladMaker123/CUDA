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

constexpr int HEAD_DIM = 64;

constexpr int Q_TILE = 16;
constexpr int KV_TILE = 64;

// 共享内存物理行跨度
constexpr int SMEM_HEAD_STRIDE = HEAD_DIM + 8;
constexpr int SMEM_P_STRIDE = KV_TILE + 8;

// WMMA矩阵乘法尺寸
constexpr int WM = 16;
constexpr int WN = 16;
constexpr int WK = 16;

// Block线程配置
constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int BLOCK_SIZE = WARPS_PER_BLOCK * WARP_SIZE;

// 向量化加载配置
constexpr int VECTOR_SIZE = 8;
constexpr int VECTORS_PER_ROW = HEAD_DIM / VECTOR_SIZE;

// 每个线程负责的历史输出累加器数量
constexpr int OUTPUTS_PER_THREAD = Q_TILE * HEAD_DIM / BLOCK_SIZE;


// Warp内最大值归约
static __device__ __forceinline__ float warpReduceMax(
    float value
)
{
    for(int offset = WARP_SIZE / 2;
        offset > 0;
        offset /= 2)
    {
        value = fmaxf(
            value,
            __shfl_down_sync(0xffffffff, value, offset)
        );
    }

    return value;
}


// Warp内求和归约
static __device__ __forceinline__ float warpReduceSum(
    float value
)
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


// 从全局内存搬运8个FP16元素到共享内存
static __device__ __forceinline__ void copyVector8(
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
        // 输入地址未对齐时使用标量加载
        #pragma unroll
        for(int i = 0; i < VECTOR_SIZE; i++)
        {
            dst[i] = src[i];
        }
    }
}


// 将共享内存中的8个FP16元素清零
static __device__ __forceinline__ void clearVector8(
    __half* dst
)
{
    *reinterpret_cast<uint4*>(dst) =
        make_uint4(0, 0, 0, 0);
}


// V5：使用Tensor Core完成两次矩阵乘法
__global__ void prefillAttentionV5BKernel(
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
    // Q、K、V分块共享内存
    __shared__ __align__(32)
        __half sQ[Q_TILE][SMEM_HEAD_STRIDE];

    __shared__ __align__(32)
        __half sK[KV_TILE][SMEM_HEAD_STRIDE];

    __shared__ __align__(32)
        __half sV[KV_TILE][SMEM_HEAD_STRIDE];

    // Tensor Core第二次矩阵乘法的输入权重
    __shared__ __align__(32)
        __half sP[Q_TILE][SMEM_P_STRIDE];

    // 先保存QK^T结果，随后复用为PV结果
    // 当前配置中KV_TILE与HEAD_DIM均为64
    __shared__ __align__(32)
        float sTile[Q_TILE][KV_TILE];

    // 每行Q独立的Online Softmax状态
    __shared__ float sM[Q_TILE];
    __shared__ float sL[Q_TILE];
    __shared__ float sAlpha[Q_TILE];

    // Block内线程编号
    const int tid = threadIdx.x;

    // Block内Warp编号
    const int warpId = tid / WARP_SIZE;

    // Warp内部线程编号
    const int laneId = tid % WARP_SIZE;

    // 当前Warp负责的输出Tile起始列
    const int warpCol = warpId * WN;

    // ========================================
    // 第一阶段：Block与Q Tile映射
    // ========================================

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

    // 当前Q Head的起始偏移量
    const int64_t qHeadOffset =
        (batch * H_Q + qHead)
        * S * HEAD_DIM;

    // 当前KV Head的起始偏移量
    const int64_t kvOffset =
        (batch * H_KV + kvHead)
        * S * HEAD_DIM;

    // 当前Block有效Q行的结束边界
    const int64_t qEnd =
        (qStart + Q_TILE < S)
        ? qStart + Q_TILE
        : S;

    // 当前Block需要遍历的KV结束边界
    const int64_t blockKVEnd =
        causal ? qEnd : S;

    // ========================================
    // 第二阶段：协作加载Q Tile
    // ========================================

    for(int i = tid;
        i < Q_TILE * VECTORS_PER_ROW;
        i += BLOCK_SIZE)
    {
        const int row =
            i / VECTORS_PER_ROW;

        const int col =
            (i % VECTORS_PER_ROW) * VECTOR_SIZE;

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

    // 初始化每行Q的Online Softmax状态
    if(tid < Q_TILE)
    {
        sM[tid] = -CUDART_INF_F;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }

    // 每个线程负责8个历史输出累加器
    float acc[OUTPUTS_PER_THREAD] = {};

    __syncthreads();

    // ========================================
    // 遍历所有有效KV Tile
    // ========================================

    for(int64_t tileStart = 0;
        tileStart < blockKVEnd;
        tileStart += KV_TILE)
    {
        // ====================================
        // 第三阶段：协作加载K、V Tile
        // ====================================

        for(int i = tid;
            i < KV_TILE * VECTORS_PER_ROW;
            i += BLOCK_SIZE)
        {
            const int row =
                i / VECTORS_PER_ROW;

            const int col =
                (i % VECTORS_PER_ROW) * VECTOR_SIZE;

            const int64_t loadRow =
                tileStart + row;

            if(loadRow < blockKVEnd)
            {
                const int64_t offset =
                    kvOffset
                    + loadRow * HEAD_DIM
                    + col;

                copyVector8(
                    K + offset,
                    &sK[row][col],
                    vectorizedKV
                );

                copyVector8(
                    V + offset,
                    &sV[row][col],
                    vectorizedKV
                );
            }
            else
            {
                clearVector8(&sK[row][col]);
                clearVector8(&sV[row][col]);
            }
        }

        // 确保K、V Tile加载完成
        __syncthreads();

        // ====================================
        // 第四阶段：Tensor Core计算QK^T
        // ====================================

        {
            // Q矩阵Fragment
            wmma::fragment<
                wmma::matrix_a,
                WM, WN, WK,
                __half,
                wmma::row_major
            > qFrag;

            // K转置矩阵Fragment
            wmma::fragment<
                wmma::matrix_b,
                WM, WN, WK,
                __half,
                wmma::col_major
            > kFrag;

            // Score累加器Fragment
            wmma::fragment<
                wmma::accumulator,
                WM, WN, WK,
                float
            > scoreFrag;

            // 初始化16×16的Score累加器
            wmma::fill_fragment(
                scoreFrag, 0.0f
            );

            // HEAD_DIM=64，共执行4个计算阶段
            #pragma unroll
            for(int d = 0; d < HEAD_DIM; d += WK)
            {
                // 所有Warp读取相同的Q Tile区域
                wmma::load_matrix_sync(
                    qFrag,
                    &sQ[0][d],
                    SMEM_HEAD_STRIDE
                );

                // 每个Warp读取对应的K Tile区域
                // 使用col_major实现逻辑转置
                wmma::load_matrix_sync(
                    kFrag,
                    &sK[warpCol][d],
                    SMEM_HEAD_STRIDE
                );

                // Tensor Core矩阵乘加
                wmma::mma_sync(
                    scoreFrag,
                    qFrag,
                    kFrag,
                    scoreFrag
                );
            }

            // 将当前Warp负责的16×16结果写入共享内存
            wmma::store_matrix_sync(
                &sTile[0][warpCol],
                scoreFrag,
                KV_TILE,
                wmma::mem_row_major
            );
        }

        // 确保整个Score Tile计算完成
        __syncthreads();

        // ====================================
        // 第五阶段：Online Softmax
        // ====================================

        // 每个Warp依次处理4行Q
        for(int row = warpId;
            row < Q_TILE;
            row += WARPS_PER_BLOCK)
        {
            const int64_t qRow =
                qStart + row;

            const bool qValid =
                qRow < S;

            // 当前Q行允许访问的KV结束边界
            const int64_t rowKVEnd =
                qValid
                ? (causal ? qRow + 1 : S)
                : 0;

            // 当前线程负责的两个Score列
            const int scoreCol0 = laneId;

            const int scoreCol1 =
                laneId + WARP_SIZE;

            // 对应整个KV Head中的行索引
            const int64_t computeRow0 =
                tileStart + scoreCol0;

            const int64_t computeRow1 =
                tileStart + scoreCol1;

            const bool valid0 =
                computeRow0 < rowKVEnd;

            const bool valid1 =
                computeRow1 < rowKVEnd;

            // 无效位置设置为负无穷
            float score0 = -CUDART_INF_F;
            float score1 = -CUDART_INF_F;

            if(valid0)
            {
                score0 =
                    sTile[row][scoreCol0] * scale;
            }

            if(valid1)
            {
                score1 =
                    sTile[row][scoreCol1] * scale;
            }

            // 首先合并线程内部的两个Score
            const float localMax =
                fmaxf(score0, score1);

            // Warp内最大值归约
            const float warpMax =
                warpReduceMax(localMax);

            // 将Lane 0的最大值广播到整个Warp
            const float tileMax =
                __shfl_sync(
                    0xffffffff, warpMax, 0
                );

            // 由Lane 0读取历史最大值
            float mOld = -CUDART_INF_F;

            if(laneId == 0)
            {
                mOld = sM[row];
            }

            mOld = __shfl_sync(
                0xffffffff, mOld, 0
            );

            // 更新历史最大值
            const float mNew =
                fmaxf(mOld, tileMax);

            // 判断当前Tile是否存在有效KV
            const bool hasValidKV =
                rowKVEnd > tileStart;

            // 计算历史状态修正系数
            const float alpha =
                hasValidKV
                ? expf(mOld - mNew)
                : 1.0f;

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

            // 将指数权重转换为FP16
            // 用于Tensor Core的PV矩阵乘法
            sP[row][scoreCol0] =
                __float2half_rn(weight0);

            sP[row][scoreCol1] =
                __float2half_rn(weight1);

            // 使用FP32权重计算Softmax分母
            const float localSum =
                weight0 + weight1;

            const float warpSum =
                warpReduceSum(localSum);

            const float tileSum =
                __shfl_sync(
                    0xffffffff, warpSum, 0
                );

            // 每行Q只由一个线程更新历史状态
            if(laneId == 0)
            {
                sM[row] = mNew;

                sL[row] =
                    alpha * sL[row] + tileSum;

                sAlpha[row] = alpha;
            }
        }

        // 确保所有指数权重与历史状态写入完成
        // 同时确保所有Warp不再读取旧的Score
        __syncthreads();

        // ====================================
        // 第六阶段：Tensor Core计算PV
        // ====================================

        {
            // 指数权重矩阵Fragment
            wmma::fragment<
                wmma::matrix_a,
                WM, WN, WK,
                __half,
                wmma::row_major
            > pFrag;

            // V矩阵Fragment
            wmma::fragment<
                wmma::matrix_b,
                WM, WN, WK,
                __half,
                wmma::row_major
            > vFrag;

            // 当前KV Tile的PV累加器
            wmma::fragment<
                wmma::accumulator,
                WM, WN, WK,
                float
            > pvFrag;

            wmma::fill_fragment(
                pvFrag, 0.0f
            );

            // KV_TILE=64，共执行4个计算阶段
            #pragma unroll
            for(int j = 0; j < KV_TILE; j += WK)
            {
                // 加载当前16×16的权重区域
                wmma::load_matrix_sync(
                    pFrag,
                    &sP[0][j],
                    SMEM_P_STRIDE
                );

                // 加载当前Warp对应的V区域
                wmma::load_matrix_sync(
                    vFrag,
                    &sV[j][warpCol],
                    SMEM_HEAD_STRIDE
                );

                // Tensor Core矩阵乘加
                wmma::mma_sync(
                    pvFrag,
                    pFrag,
                    vFrag,
                    pvFrag
                );
            }

            // 复用原来的Score共享内存
            // 保存当前KV Tile的PV计算结果
            wmma::store_matrix_sync(
                &sTile[0][warpCol],
                pvFrag,
                HEAD_DIM,
                wmma::mem_row_major
            );
        }

        // 确保整个PV Tile计算完成
        __syncthreads();

        // ====================================
        // 第七阶段：修正历史输出并累加
        // ====================================

        #pragma unroll
        for(int e = 0; e < OUTPUTS_PER_THREAD; e++)
        {
            // 当前线程负责的输出元素线性索引
            const int i =
                tid + e * BLOCK_SIZE;

            const int row =
                i / HEAD_DIM;

            const int col =
                i % HEAD_DIM;

            // 当前Q行的历史状态修正系数
            const float alpha =
                sAlpha[row];

            // 当前KV Tile的PV计算结果
            const float value =
                sTile[row][col];

            // 修正历史输出并累加当前Tile结果
            acc[e] = fmaf(
                alpha,
                acc[e],
                value
            );
        }

        // 防止下一轮提前覆盖共享内存
        __syncthreads();
    }

    // ========================================
    // 第八阶段：最终归一化与输出
    // ========================================

    #pragma unroll
    for(int e = 0; e < OUTPUTS_PER_THREAD; e++)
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


// V5算子接口
at::Tensor prefillAttentionV5B(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    bool causal
)
{
    // 检查设备
    TORCH_CHECK(
        Q.is_cuda() && K.is_cuda() && V.is_cuda(),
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

    // 检查张量维度
    TORCH_CHECK(
        Q.dim() == 4 &&
        K.dim() == 4 &&
        V.dim() == 4,
        "Q, K and V must be 4D tensors"
    );

    // 检查连续存储
    TORCH_CHECK(
        Q.is_contiguous() &&
        K.is_contiguous() &&
        V.is_contiguous(),
        "Q, K and V must be contiguous"
    );

    // 获取张量形状
    const int64_t B = Q.size(0);
    const int64_t H_Q = Q.size(1);
    const int64_t H_KV = K.size(1);
    const int64_t S = Q.size(2);
    const int64_t D = Q.size(3);

    // 检查基本形状
    TORCH_CHECK(
        B > 0 && H_Q > 0 &&
        H_KV > 0 && S > 0,
        "Invalid tensor shape"
    );

    TORCH_CHECK(
        D == HEAD_DIM,
        "V5 only supports HEAD_DIM = 64"
    );

    TORCH_CHECK(
        H_Q % H_KV == 0,
        "H_Q must be divisible by H_KV"
    );

    // 检查K、V形状
    TORCH_CHECK(
        K.size(0) == B &&
        K.size(2) == S &&
        K.size(3) == D,
        "Invalid K shape"
    );

    TORCH_CHECK(
        V.sizes() == K.sizes(),
        "V shape must match K shape"
    );

    // 计算GQA分组大小
    const int64_t GROUP_SIZE =
        H_Q / H_KV;

    // 每个Q Head包含的Q Tile数量
    const int64_t qTileCount =
        (S - 1) / Q_TILE + 1;

    // 检查Grid Size
    TORCH_CHECK(
        B <= std::numeric_limits<int>::max()
             / H_Q / qTileCount,
        "Grid size is too large"
    );

    const int64_t gridSize =
        B * H_Q * qTileCount;

    // 设置当前CUDA设备
    const c10::cuda::CUDAGuard deviceGuard(
        Q.device()
    );

    // 获取当前CUDA Stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            Q.get_device()
        );

    // 创建输出张量
    auto O = at::empty_like(Q);

    // 获取设备指针
    const auto* qPtr =
        reinterpret_cast<const __half*>(
            Q.data_ptr<at::Half>()
        );

    const auto* kPtr =
        reinterpret_cast<const __half*>(
            K.data_ptr<at::Half>()
        );

    const auto* vPtr =
        reinterpret_cast<const __half*>(
            V.data_ptr<at::Half>()
        );

    auto* oPtr =
        reinterpret_cast<__half*>(
            O.data_ptr<at::Half>()
        );

    // 检查Q是否满足128-bit加载的对齐要求
    const bool vectorizedQ =
        reinterpret_cast<std::uintptr_t>(
            qPtr
        ) % 16 == 0;

    // 检查K、V是否满足128-bit加载的对齐要求
    const bool vectorizedKV =
        reinterpret_cast<std::uintptr_t>(
            kPtr
        ) % 16 == 0 &&
        reinterpret_cast<std::uintptr_t>(
            vPtr
        ) % 16 == 0;

    // 计算Attention缩放系数
    const float scale =
        1.0f / std::sqrt(
            static_cast<float>(D)
        );

    // 启动CUDA Kernel
    prefillAttentionV5BKernel<<<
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