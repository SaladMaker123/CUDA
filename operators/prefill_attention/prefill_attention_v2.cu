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
constexpr int BLOCK_SIZE = 64;
constexpr int KV_TILE = 64;

constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;


// Warp 内最大值归约
__device__ __forceinline__ float warpReduceMax(float value)
{
    for(int offset = WARP_SIZE / 2;offset > 0;offset /= 2)
    {
        value = fmaxf(value,__shfl_down_sync(0xffffffff, value, offset));
    }
    return value;
}
// Warp 内求和归约
__device__ __forceinline__ float warpReduceSum(float value)
{
    for(int offset = WARP_SIZE / 2;offset > 0;offset /= 2)
    {
        value += __shfl_down_sync(0xffffffff,value,offset);
    }
    return value;
}
// V2：Online Softmax + 算子融合 + Warp Shuffle
__global__ void prefillAttentionV2Kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ O,
    int64_t H_Q,
    int64_t H_KV,
    int64_t S,
    int64_t GROUP_SIZE,
    float scale,
    bool causal
)
{
    // 共享内存
    __shared__ float sQ[HEAD_DIM];
    __shared__ float sWeight[KV_TILE];

    __shared__ float sWarpMax[NUM_WARPS];
    __shared__ float sWarpSum[NUM_WARPS];

    // 线程及 Warp 编号
    const int tid = threadIdx.x;

    const int warpId = tid / WARP_SIZE;
    const int laneId = tid % WARP_SIZE;

    // Block 与 Q 行映射
    const int64_t blockId = blockIdx.x;

    const int64_t qRow = blockId % S;
    const int64_t qHead = (blockId / S) % H_Q;
    const int64_t batch = blockId / (H_Q * S);

    // GQA Head 映射
    const int64_t kvHead = qHead / GROUP_SIZE;

    // Q 行与 KV Head 起始偏移量
    const int64_t qOffset =((batch * H_Q + qHead) * S + qRow) * HEAD_DIM;
    const int64_t kvOffset =(batch * H_KV + kvHead) * S * HEAD_DIM;
    // 将当前 Q 行加载到共享内存
    sQ[tid] = __half2float(Q[qOffset + tid]);
    __syncthreads();
    // Online Softmax 历史状态
    float m = -CUDART_INF_F;
    float l = 0.0f;
    float acc = 0.0f;

    // 确定有效 KV 行范围
    const int64_t kvEnd = causal ? qRow + 1 : S;

    // 遍历 KV Tile
    for(int64_t tileStart = 0; tileStart < kvEnd; tileStart += KV_TILE)
    {
        const int64_t kvRow = tileStart + tid;
        const int validCount =(kvEnd - tileStart < KV_TILE) ? static_cast<int>(kvEnd - tileStart) : KV_TILE;
        // ========================================
        // 第一阶段：计算 QK^T
        // ========================================
        float score = -CUDART_INF_F;
        if(kvRow < kvEnd)
        {
            float dot = 0.0f;
            const int64_t kOffset = kvOffset + kvRow * HEAD_DIM;
            for(int d = 0; d < HEAD_DIM; d++)
            {
                const float q = sQ[d];
                const float k = __half2float(K[kOffset + d]);
                dot = fmaf(q, k, dot);
            }
            score = dot * scale;
        }
        // ========================================
        // 第二阶段：Warp Shuffle 最大值归约
        // ========================================

        const float warpMax = warpReduceMax(score);
        // 每个 Warp 的 Lane 0 保存归约结果
        if(laneId == 0)
        {
            sWarpMax[warpId] = warpMax;
        }
        __syncthreads();
        // 合并两个 Warp 的最大值
        const float tileMax = fmaxf(sWarpMax[0], sWarpMax[1]);
        // ========================================
        // 第三阶段：更新 Online Softmax 状态
        // ========================================
        const float mNew = fmaxf(m, tileMax);
        const float alpha = expf(m - mNew);
        float weight = 0.0f;
        if(kvRow < kvEnd)
        {
            weight = expf(score - mNew);
        }
        // 保存当前 Tile 的指数权重
        sWeight[tid] = weight;
        // ========================================
        // 第四阶段：Warp Shuffle 求和归约
        // ========================================
        const float warpSum = warpReduceSum(weight);
        // 每个 Warp 的 Lane 0 保存归约结果
        if(laneId == 0)
        {
            sWarpSum[warpId] = warpSum;
        }
        __syncthreads();
        // 合并两个 Warp 的求和结果
        const float tileSum = sWarpSum[0] + sWarpSum[1];
        // 修正历史 Softmax 分母
        l = alpha * l + tileSum;
        // 修正历史输出累加器
        acc *= alpha;
        // ========================================
        // 第五阶段：计算未归一化的 PV
        // ========================================

        for(int j = 0; j < validCount; j++)
        {
            const int64_t vRow = tileStart + j;
            const int64_t vOffset = kvOffset + vRow * HEAD_DIM + tid;
            const float value = __half2float(V[vOffset]);

            acc = fmaf(sWeight[j],value,acc);
        }
        // 更新历史最大值
        m = mNew;
        // 防止下一轮覆盖当前 Tile 的共享内存
        __syncthreads();
    }

    // ========================================
    // 第六阶段：最终归一化并写回输出
    // ========================================
    O[qOffset + tid] = __float2half_rn(acc / l);
}

// V2 算子接口
at::Tensor prefillAttentionV2(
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
        "V2 only supports HEAD_DIM = 64"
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

    // 检查 Grid Size
    TORCH_CHECK(
        B <= std::numeric_limits<int>::max() / H_Q / S,
        "Grid size is too large"
    );

    const int64_t gridSize = B * H_Q * S;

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
    prefillAttentionV2Kernel<<<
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
        scale,
        causal
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return O;
}