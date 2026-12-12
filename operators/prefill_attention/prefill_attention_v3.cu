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
constexpr int THREADS_PER_Q = 64;
constexpr int BLOCK_SIZE = Q_TILE * THREADS_PER_Q;
constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_Q = THREADS_PER_Q / WARP_SIZE;
// Warp 内最大值归约
static __device__ __forceinline__ float warpReduceMax(float value)
{
    for(int offset = WARP_SIZE / 2;offset > 0;offset /= 2)
    {
        value = fmaxf(value,__shfl_down_sync(0xffffffff, value, offset));
    }
    return value;
}
// Warp 内求和归约
static __device__ __forceinline__ float warpReduceSum(float value)
{
    for(int offset = WARP_SIZE / 2;offset > 0;offset /= 2)
    {
        value += __shfl_down_sync(0xffffffff,value,offset);
    }
    return value;
}
// V3：多 Q 行分块与 KV 共享内存复用
__global__ void prefillAttentionV3Kernel(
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
    bool causal
)
{
    // Q、K、V 分块共享内存
    __shared__ float sQ[Q_TILE][HEAD_DIM];
    __shared__ float sK[KV_TILE][HEAD_DIM + 1];
    __shared__ float sV[KV_TILE][HEAD_DIM];
    // 每行 Q 独立的指数权重
    __shared__ float sWeight[Q_TILE][KV_TILE];
    // 每个 Group 独立的 Warp 归约空间
    __shared__ float sWarpMax[Q_TILE][WARPS_PER_Q];
    __shared__ float sWarpSum[Q_TILE][WARPS_PER_Q];
    // Block 内线程编号
    const int tid = threadIdx.x;
    // Q Tile 内部的行索引，同时也是 Group 编号
    const int qLocal = tid / THREADS_PER_Q;
    // Group 内部的线程编号
    const int groupTid = tid % THREADS_PER_Q;
    // Group 内部的 Warp 编号
    const int warpId = groupTid / WARP_SIZE;
    // Warp 内部的线程编号
    const int laneId = groupTid % WARP_SIZE;
    // ========================================
    // 第一阶段：Block 与 Q Tile 映射
    // ========================================
    const int64_t blockId = blockIdx.x;
    const int64_t qTileId = blockId % qTileCount;
    const int64_t qHead =(blockId / qTileCount) % H_Q;
    const int64_t batch = blockId / (H_Q * qTileCount);
    // 当前 Q Tile 在 Q Head 中的起始行
    const int64_t qStart = qTileId * Q_TILE;
    // 当前 Group 在 Q Head 中负责的具体行
    const int64_t qRow = qStart + qLocal;

    const bool qValid = qRow < S;
    const int64_t kvHead = qHead / GROUP_SIZE;

    // 当前 Q 行相对于整个 Q 张量的起始偏移量
    const int64_t qOffset =((batch * H_Q + qHead) * S + qRow) * HEAD_DIM;
    // 当前 KV Head 相对于整个 K、V 张量的起始偏移量
    const int64_t kvOffset =(batch * H_KV + kvHead) * S * HEAD_DIM;

    // ========================================
    // 第二阶段：加载 Q Tile
    // ========================================
    if(qValid)
    {
        sQ[qLocal][groupTid] = __half2float(Q[qOffset + groupTid]);
    }
    else
    {
        sQ[qLocal][groupTid] = 0.0f;
    }
    __syncthreads();

    float m = -CUDART_INF_F;
    float l = 0.0f;
    float acc = 0.0f;
    // 当前 Block 中有效 Q 行的结束边界
    const int64_t qEnd =(qStart + Q_TILE < S) ? qStart + Q_TILE : S;
    // 整个 Block 需要遍历的 KV 结束边界
    const int64_t blockKVEnd = causal ? qEnd : S;
    // 当前 Group 允许访问的 KV 结束边界
    const int64_t rowKVEnd = qValid ? (causal ? qRow + 1 : S) : 0;

    // ========================================
    // 遍历所有有效 KV Tile
    // ========================================

    for(int64_t tileStart = 0;tileStart < blockKVEnd;tileStart += KV_TILE)
    {
        // ====================================
        // 第三阶段：协作加载 K、V Tile
        // ====================================
        for(int i = tid;i < KV_TILE * HEAD_DIM;i += BLOCK_SIZE)
        {
            const int row = i / HEAD_DIM;
            const int col = i % HEAD_DIM;
            const int64_t loadRow = tileStart + row;
            if(loadRow < blockKVEnd)
            {
                const int64_t offset = kvOffset + loadRow * HEAD_DIM + col;
                sK[row][col] =__half2float(K[offset]);
                sV[row][col] =__half2float(V[offset]);
            }
            else
            {
                sK[row][col] = 0.0f;
                sV[row][col] = 0.0f;
            }
        }
            __syncthreads();
            // 当前线程负责计算的 K 行在 KV Head 中的索引
            const int64_t computeRow = tileStart + groupTid;
            // 当前 Group 剩余的有效 KV 行数
            const int64_t remaining = rowKVEnd - tileStart;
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
            // 第四阶段：计算 QK^T
            // ====================================
            float score = -CUDART_INF_F;
            if(computeRow < rowKVEnd)
            {
                float dot = 0.0f;
                for(int d = 0; d < HEAD_DIM; d++)
                {
                    const float q = sQ[qLocal][d];
                    const float k = sK[groupTid][d];
                    dot = fmaf(q, k, dot);
                }
                score = dot * scale;
            }
            // ====================================
            // 第五阶段：最大值归约
            // ====================================
            const float warpMax = warpReduceMax(score);
            if(laneId == 0)
            {
                sWarpMax[qLocal][warpId] = warpMax;
            }
            __syncthreads();
            const float tileMax = fmaxf(sWarpMax[qLocal][0],sWarpMax[qLocal][1]);
            // ====================================
            // 第六阶段：更新 Online Softmax 状态
            // ====================================
            const float mNew = fmaxf(m, tileMax);
            const float alpha = validCount > 0 ? expf(m - mNew) : 1.0f;
            float weight = 0.0f;
            if(computeRow < rowKVEnd)
            {
                weight = expf(score - mNew);
            }
            sWeight[qLocal][groupTid] = weight;
            // ====================================
            // 第七阶段：指数权重求和归约
            // ====================================
            const float warpSum = warpReduceSum(weight);
            if(laneId == 0)
            {
                sWarpSum[qLocal][warpId] = warpSum;
            }
            __syncthreads();
            const float tileSum = sWarpSum[qLocal][0] + sWarpSum[qLocal][1];
            l = alpha * l + tileSum;
            acc *= alpha;
            // ====================================
            // 第八阶段：计算未归一化的 PV
            // ====================================
            for(int j = 0; j < validCount; j++)
            {
                // 当前线程负责 V Tile 的指定列
                const float value = sV[j][groupTid];
                // 将指数权重与 V 元素进行乘加
                acc = fmaf(sWeight[qLocal][j],value,acc);
            }
            m = mNew;
            __syncthreads();

    }
    if(qValid)
    {
        O[qOffset + groupTid] = __float2half_rn(acc / l);
    }
}
// V3 算子接口
at::Tensor prefillAttentionV3(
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
        "V3 only supports HEAD_DIM = 64"
    );

    TORCH_CHECK(
        H_Q % H_KV == 0,
        "H_Q must be divisible by H_KV"
    );

    // 检查 K 和 V 的形状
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

    // 计算 GQA 分组大小
    const int64_t GROUP_SIZE = H_Q / H_KV;

    // 每个 Q Head 的 Q Tile 数量
    const int64_t qTileCount =
        (S - 1) / Q_TILE + 1;

    // 检查 Grid Size
    TORCH_CHECK(
        B <= std::numeric_limits<int>::max()
             / H_Q / qTileCount,
        "Grid size is too large"
    );

    // 计算整个 Grid 的 Block 数量
    const int64_t gridSize =
        B * H_Q * qTileCount;

    // 设置当前 CUDA 设备
    const c10::cuda::CUDAGuard deviceGuard(Q.device());

    // 获取当前 CUDA Stream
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

    // 计算 Attention 缩放系数
    const float scale =
        1.0f / std::sqrt(static_cast<float>(D));

    // 启动 CUDA Kernel
    prefillAttentionV3Kernel<<<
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
        causal
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return O;
}
