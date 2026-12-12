#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <cmath>
#include <limits>

constexpr int HEAD_DIM = 64;
constexpr int Q_TILE = 4;
constexpr int KV_TILE = 64;

constexpr int THREADS_PER_Q = 32;
constexpr int BLOCK_SIZE = Q_TILE * THREADS_PER_Q;

constexpr int WARP_SIZE = 32;
constexpr int ELEMENTS_PER_THREAD = 2;

constexpr int VECTOR_SIZE = 8;
constexpr int PAIRS_PER_ROW = HEAD_DIM / 2;
constexpr int VECTORS_PER_ROW = HEAD_DIM / VECTOR_SIZE;
constexpr int VECTOR_PAIRS = VECTOR_SIZE / 2;


// Warp 内最大值归约
static __device__ __forceinline__ float warpReduceMax(float value)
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


// Warp 内求和归约
static __device__ __forceinline__ float warpReduceSum(float value)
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


// 将一个32-bit整数中的两个FP16元素
// 按照原始二进制位重新组合成half2
static __device__ __forceinline__ __half2 unpackHalf2(
    uint32_t bits
)
{
    const unsigned short low =
        static_cast<unsigned short>(bits);

    const unsigned short high =
        static_cast<unsigned short>(bits >> 16);

    return __halves2half2(
        __ushort_as_half(low),
        __ushort_as_half(high)
    );
}


// 标量加载两个FP16元素并组合成half2
static __device__ __forceinline__ __half2 loadHalf2(
    const __half* ptr
)
{
    return __halves2half2(
        ptr[0],
        ptr[1]
    );
}


// V4：寄存器分块与128-bit向量化加载
__global__ void prefillAttentionV4Kernel(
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
    bool vectorizedKV
)
{
    // 使用half2降低共享内存容量
    __shared__ __half2 sQ[Q_TILE][PAIRS_PER_ROW];

    // 增加一个half2的Padding
    __shared__ __half2 sK[KV_TILE][PAIRS_PER_ROW + 1];

    __shared__ __half2 sV[KV_TILE][PAIRS_PER_ROW];

    // 指数权重仍然使用FP32
    __shared__ float sWeight[Q_TILE][KV_TILE];

    // Block内线程编号
    const int tid = threadIdx.x;

    // 当前Group对应的Q Tile局部行号
    const int qLocal = tid / THREADS_PER_Q;

    // Group内部的线程编号
    const int groupTid = tid % THREADS_PER_Q;

    // 当前线程负责的两个Score列
    const int scoreCol0 = groupTid;
    const int scoreCol1 = groupTid + WARP_SIZE;

    // 当前线程负责的两个输出列
    const int outCol0 = groupTid * ELEMENTS_PER_THREAD;
    const int outCol1 = outCol0 + 1;

    const __half2 zero = __float2half2_rn(0.0f);

    // ========================================
    // 第一阶段：Block与Q Tile映射
    // ========================================

    const int64_t blockId = blockIdx.x;

    const int64_t qTileId = blockId % qTileCount;

    const int64_t qHead =
        (blockId / qTileCount) % H_Q;

    const int64_t batch =
        blockId / (H_Q * qTileCount);

    const int64_t qStart = qTileId * Q_TILE;

    const int64_t qRow = qStart + qLocal;

    const bool qValid = qRow < S;

    const int64_t kvHead = qHead / GROUP_SIZE;

    const int64_t qOffset =
        ((batch * H_Q + qHead) * S + qRow)
        * HEAD_DIM;

    const int64_t kvOffset =
        (batch * H_KV + kvHead)
        * S * HEAD_DIM;

    // ========================================
    // 第二阶段：加载Q Tile
    // ========================================

    if(qValid)
    {
        sQ[qLocal][groupTid] =
            loadHalf2(Q + qOffset + outCol0);
    }
    else
    {
        sQ[qLocal][groupTid] = zero;
    }

    __syncthreads();

    // 每行Q独立的Online Softmax状态
    float m = -CUDART_INF_F;
    float l = 0.0f;

    // 每个线程负责两个输出累加器
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const int64_t qEnd =
        (qStart + Q_TILE < S)
        ? qStart + Q_TILE
        : S;

    const int64_t blockKVEnd =
        causal ? qEnd : S;

    const int64_t rowKVEnd =
        qValid ? (causal ? qRow + 1 : S) : 0;

    // ========================================
    // 遍历所有有效KV Tile
    // ========================================

    for(int64_t tileStart = 0;
        tileStart < blockKVEnd;
        tileStart += KV_TILE)
    {
        // ====================================
        // 第三阶段：128-bit协作加载K、V
        // ====================================

        for(int i = tid;
            i < KV_TILE * VECTORS_PER_ROW;
            i += BLOCK_SIZE)
        {
            // 当前向量在KV Tile中的行索引
            const int row = i / VECTORS_PER_ROW;

            // 当前向量的起始FP16列索引
            const int col =
                (i % VECTORS_PER_ROW) * VECTOR_SIZE;

            // 当前向量在half2数组中的起始列索引
            const int pairStart = col / 2;

            // 当前加载行在整个KV Head中的索引
            const int64_t loadRow = tileStart + row;

            if(loadRow < blockKVEnd)
            {
                const int64_t offset =
                    kvOffset + loadRow * HEAD_DIM + col;

                if(vectorizedKV)
                {
                    // 一次加载8个FP16元素
                    const uint4 kVec =
                        *reinterpret_cast<const uint4*>(
                            K + offset
                        );

                    const uint4 vVec =
                        *reinterpret_cast<const uint4*>(
                            V + offset
                        );

                    // 将K的128-bit数据拆分为4个half2
                    sK[row][pairStart] =
                        unpackHalf2(kVec.x);

                    sK[row][pairStart + 1] =
                        unpackHalf2(kVec.y);

                    sK[row][pairStart + 2] =
                        unpackHalf2(kVec.z);

                    sK[row][pairStart + 3] =
                        unpackHalf2(kVec.w);

                    // 将V的128-bit数据拆分为4个half2
                    sV[row][pairStart] =
                        unpackHalf2(vVec.x);

                    sV[row][pairStart + 1] =
                        unpackHalf2(vVec.y);

                    sV[row][pairStart + 2] =
                        unpackHalf2(vVec.z);

                    sV[row][pairStart + 3] =
                        unpackHalf2(vVec.w);
                }
                else
                {
                    // 地址未对齐时退回标量加载
                    #pragma unroll
                    for(int p = 0; p < VECTOR_PAIRS; p++)
                    {
                        sK[row][pairStart + p] =
                            loadHalf2(K + offset + p * 2);

                        sV[row][pairStart + p] =
                            loadHalf2(V + offset + p * 2);
                    }
                }
            }
            else
            {
                // 无效KV行使用0填充
                #pragma unroll
                for(int p = 0; p < VECTOR_PAIRS; p++)
                {
                    sK[row][pairStart + p] = zero;
                    sV[row][pairStart + p] = zero;
                }
            }
        }

        __syncthreads();

        // 当前线程负责计算的两行K
        const int64_t computeRow0 =
            tileStart + scoreCol0;

        const int64_t computeRow1 =
            tileStart + scoreCol1;

        // 判断两个Score是否有效
        const bool valid0 =
            computeRow0 < rowKVEnd;

        const bool valid1 =
            computeRow1 < rowKVEnd;

        // 当前Group剩余的有效KV行数
        const int64_t remaining =
            rowKVEnd - tileStart;

        int validCount;

        if(remaining <= 0)
        {
            validCount = 0;
        }
        else if(remaining < KV_TILE)
        {
            validCount = static_cast<int>(remaining);
        }
        else
        {
            validCount = KV_TILE;
        }

        // ====================================
        // 第四阶段：寄存器分块计算QK^T
        // ====================================

        float dot0 = 0.0f;
        float dot1 = 0.0f;

        // 两个Score均无效时跳过点积计算
        if(valid0)
        {
            for(int d = 0; d < PAIRS_PER_ROW; d++)
            {
                // 一次读取两个Q元素并转换为FP32
                const float2 q =
                    __half22float2(sQ[qLocal][d]);

                // 读取两行K中对应的元素
                const float2 k0 =
                    __half22float2(sK[scoreCol0][d]);

                const float2 k1 =
                    __half22float2(sK[scoreCol1][d]);

                // 同一份Q数据参与两个Score的计算
                dot0 = fmaf(q.x, k0.x, dot0);
                dot0 = fmaf(q.y, k0.y, dot0);

                dot1 = fmaf(q.x, k1.x, dot1);
                dot1 = fmaf(q.y, k1.y, dot1);
            }
        }

        // 无效Score设置为负无穷
        const float score0 =
            valid0 ? dot0 * scale : -CUDART_INF_F;

        const float score1 =
            valid1 ? dot1 * scale : -CUDART_INF_F;

        // ====================================
        // 第五阶段：Warp最大值归约
        // ====================================

        // 首先合并当前线程的两个Score
        const float localMax =
            fmaxf(score0, score1);

        // 一个Warp完成当前Q行的最大值归约
        const float warpMax =
            warpReduceMax(localMax);

        // 将Lane 0的结果广播给整个Warp
        const float tileMax =
            __shfl_sync(0xffffffff, warpMax, 0);

        // ====================================
        // 第六阶段：更新Online Softmax状态
        // ====================================

        const float mNew = fmaxf(m, tileMax);

        const float alpha =
            validCount > 0
            ? expf(m - mNew)
            : 1.0f;

        float weight0 = 0.0f;
        float weight1 = 0.0f;

        if(valid0)
        {
            weight0 = expf(score0 - mNew);
        }

        if(valid1)
        {
            weight1 = expf(score1 - mNew);
        }

        // 保存当前线程负责的两个指数权重
        sWeight[qLocal][scoreCol0] = weight0;
        sWeight[qLocal][scoreCol1] = weight1;

        // ====================================
        // 第七阶段：Warp求和归约
        // ====================================

        // 首先合并当前线程的两个权重
        const float localSum =
            weight0 + weight1;

        const float warpSum =
            warpReduceSum(localSum);

        // 广播整个Q行的指数权重累加和
        const float tileSum =
            __shfl_sync(0xffffffff, warpSum, 0);

        // 修正历史Softmax分母
        l = alpha * l + tileSum;

        // 修正两个历史输出累加器
        acc0 *= alpha;
        acc1 *= alpha;

        // 确保指数权重全部写入共享内存
        __syncthreads();

        // ====================================
        // 第八阶段：寄存器分块计算PV
        // ====================================

        for(int j = 0; j < validCount; j++)
        {
            // 当前Weight只需要加载一次
            const float weight =
                sWeight[qLocal][j];

            // 一次读取两个相邻的V元素
            const float2 value =
                __half22float2(sV[j][groupTid]);

            // 同一个Weight参与两个输出元素的计算
            acc0 = fmaf(weight, value.x, acc0);
            acc1 = fmaf(weight, value.y, acc1);
        }

        // 更新历史最大值
        m = mNew;

        // 防止下一轮提前覆盖共享内存
        __syncthreads();
    }

    // ========================================
    // 第九阶段：最终归一化与写回
    // ========================================

    if(qValid)
    {
        O[qOffset + outCol0] =
            __float2half_rn(acc0 / l);

        O[qOffset + outCol1] =
            __float2half_rn(acc1 / l);
    }
}


// V4算子接口
at::Tensor prefillAttentionV4(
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
        "V4 only supports HEAD_DIM = 64"
    );

    TORCH_CHECK(
        H_Q % H_KV == 0,
        "H_Q must be divisible by H_KV"
    );

    // 检查K和V的形状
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
    const int64_t GROUP_SIZE = H_Q / H_KV;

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
    const c10::cuda::CUDAGuard deviceGuard(Q.device());

    // 获取当前CUDA Stream
    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(Q.get_device());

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

    // 检查K、V是否满足128-bit加载的对齐要求
    const bool vectorizedKV =
        reinterpret_cast<std::uintptr_t>(kPtr) % 16 == 0 &&
        reinterpret_cast<std::uintptr_t>(vPtr) % 16 == 0;

    // 计算Attention缩放系数
    const float scale =
        1.0f / std::sqrt(static_cast<float>(D));

    // 启动CUDA Kernel
    prefillAttentionV4Kernel<<<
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
        vectorizedKV
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return O;
}