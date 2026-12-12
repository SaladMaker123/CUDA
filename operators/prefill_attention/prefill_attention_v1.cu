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
// 每个 Head 的特征维度
constexpr int HEAD_DIM = 64;

// 每个 Block 的线程数量
constexpr int BLOCK_SIZE = 64;

// 每轮处理的 KV Token 数量
constexpr int KV_TILE = 64;
// V1：Online Softmax + 算子融合
__global__ void prefillAttentionV1Kernel(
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
    //保存当前block负责的Q行
    __shared__ float sQ[HEAD_DIM];

    //保存当前TILE的未归一化指数权重
    __shared__ float sWeight[KV_TILE];

    //用于最大值规约和求和规约
    __shared__ float sReduce[BLOCK_SIZE];

    // 第1步：Block 与 GQA Head 映射
    const int tid = threadIdx.x;
    const int64_t blockId = blockIdx.x;

    //当前Q Head内部的行编号
    const int64_t qRow = blockId % S;

    //当前block负责的Q Head
    const int64_t qHead = (blockId / S) % H_Q;

    //当前batch编号
    const int64_t batch = blockId / (H_Q * S);

    // 根据 GQA 分组确定对应的 KV Head
    const int64_t kvHead = qHead / GROUP_SIZE;

    // 第2步：计算全局内存偏移量(当前 Q 行的起始元素偏移量)
    // O 与 Q 布局相同，因此共用该偏移量
    const int64_t qOffset = ((batch * H_Q + qHead) * S + qRow) * HEAD_DIM;

    // 当前 KV Head 的起始元素偏移量
    // K 和 V 布局相同，因此共用该偏移量
    const int64_t kvOffset = (batch * H_KV + kvHead) * S * HEAD_DIM;

    // 第3步：加载当前 Q 行
    // 每个线程加载一个元素,64个线程共同加载完整的一行
    sQ[tid] = __half2float(Q[qOffset + tid]);
    __syncthreads();

    // 第4步：初始化 Online Softmax 状态
    // 已处理区域的历史最大值
    float m = -CUDART_INF_F;
    // 已处理区域的指数累加和
    float l = 0.0f;
    //当前线程负责的输出元素累加器
    float acc = 0.0f;
    // 第5步：确定有效 KV 行范围
    const int64_t kvEnd = causal? qRow + 1 : S;
    // 第6步：循环遍历所有有效 KV Tile
    for(int64_t tileStart = 0;tileStart < kvEnd;tileStart += KV_TILE)
    {
        const int64_t kvRow = tileStart + tid;
        // 处理最后一个 Tile 不足64行的情况
        const int validCount = (kvEnd - tileStart < KV_TILE)? static_cast<int>(kvEnd - tileStart): KV_TILE;

        float score = -CUDART_INF_F;
        if(kvRow < kvEnd)
        {
            float dot = 0.0f;
            // 当前线程负责的 K 行起始地址
            const int64_t kOffset = kvOffset + kvRow * HEAD_DIM;
            for(int d = 0;d < HEAD_DIM;d++)
            {
                const float q = sQ[d];
                const float k = __half2float(K[kOffset + d]);
                dot = fmaf(q, k, dot);
            }
            score = dot * scale;
        }
        sReduce[tid] = score;
        __syncthreads();
        // 共享内存树形最大值归约
        for(int stride = BLOCK_SIZE / 2;stride > 0;stride /= 2)
        {
            if(tid < stride)
            {
                sReduce[tid] = fmaxf(sReduce[tid],sReduce[tid + stride]);
            }
            __syncthreads();
        }
        const float tileMax = sReduce[0];
        __syncthreads();
        const float mNew = fmaxf(m,tileMax);
        const float alpha = expf(m - mNew);
        float weight = 0.0f;
        if(kvRow < kvEnd)
        {
            weight = expf(score - mNew);
        }
        sWeight[tid] = weight;
        //计算当前 Tile 的指数累加和
        sReduce[tid] = weight;
        __syncthreads();
        for(int stride = BLOCK_SIZE / 2;stride > 0;stride /= 2)
        {
            if(tid < stride)
            {
                sReduce[tid] += sReduce[tid + stride];
            }
            __syncthreads();
        }
        // 当前 Tile 所有有效指数权重的累加和
        const float tileSum = sReduce[0];
        l = alpha * l + tileSum;
        acc *= alpha;

        //计算当前 Tile 的 PV 并累加
        for(int j = 0;j < validCount;++j)
        {
            // 当前参与计算的 V 行编号
            const int64_t vRow = tileStart + j;
            const int64_t vOffset = kvOffset + vRow * HEAD_DIM + tid;
            const float value = __half2float(V[vOffset]);
            acc = fmaf(sWeight[j],value,acc);
        }
        // 保存当前最大值，供下一轮 Tile 使用
        m = mNew;
        __syncthreads();
    }
    // 第7步：执行最终 Softmax 归一化
    O[qOffset + tid] = __float2half_rn(acc / l);
}
// V1 启动函数

at::Tensor prefillAttentionV1(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    bool causal
)
{
    // 第1步：检查输入张量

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

    TORCH_CHECK(
        Q.scalar_type() == at::kHalf &&
        K.scalar_type() == at::kHalf &&
        V.scalar_type() == at::kHalf,
        "Only FP16 is supported"
    );

    TORCH_CHECK(
        Q.dim() == 4 &&
        K.dim() == 4 &&
        V.dim() == 4,
        "Expected BHSD layout"
    );

    TORCH_CHECK(
        Q.is_contiguous() &&
        K.is_contiguous() &&
        V.is_contiguous(),
        "Q, K and V must be contiguous"
    );


    // 第2步：获取张量维度

    // Batch 数量
    const int64_t B = Q.size(0);

    // Q Head 数量
    const int64_t H_Q = Q.size(1);

    // 序列长度，即每个 Head 的行数
    const int64_t S = Q.size(2);

    // Head 特征维度，即每个 Head 的列数
    const int64_t D = Q.size(3);

    // KV Head 数量
    const int64_t H_KV = K.size(1);

    // 检查各维度是否合法
    TORCH_CHECK(
        B > 0 &&
        H_Q > 0 &&
        H_KV > 0 &&
        S > 0,
        "All dimensions must be positive"
    );

    // 当前版本固定 Head Dimension 为64
    TORCH_CHECK(
        D == HEAD_DIM,
        "V1 requires HEAD_DIM = 64"
    );

    // 检查 GQA 分组是否合法
    TORCH_CHECK(
        H_Q % H_KV == 0,
        "H_Q must be divisible by H_KV"
    );

    // 检查 K 的形状
    TORCH_CHECK(
        K.size(0) == B &&
        K.size(2) == S &&
        K.size(3) == D,
        "Invalid K shape"
    );

    // 检查 K 和 V 的形状是否一致
    TORCH_CHECK(
        V.sizes() == K.sizes(),
        "K and V must have the same shape"
    );


    // 第3步：计算 GQA 参数和 Grid 大小

    // 每个 KV Head 对应的 Q Head 数量
    const int64_t GROUP_SIZE =
        H_Q / H_KV;

    // 一个 Block 负责一个 Q Head 中的一行
    // Block 总数等于完整 Q 矩阵的总行数
    const int64_t gridSize =
        B * H_Q * S;

    TORCH_CHECK(
        gridSize <=
        std::numeric_limits<int>::max(),
        "Grid size is too large"
    );


    // 第4步：设置 CUDA 设备和 Stream

    const c10::cuda::CUDAGuard deviceGuard(
        Q.device()
    );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            Q.get_device()
        ).stream();


    // 第5步：分配输出张量

    // O 的形状与 Q 完全相同
    // 不再分配完整的 Score 和 P 中间矩阵
    auto O = at::empty_like(Q);


    // 第6步：获取张量的数据指针

    const __half* QPtr =
        reinterpret_cast<const __half*>(
            Q.data_ptr<at::Half>()
        );

    const __half* KPtr =
        reinterpret_cast<const __half*>(
            K.data_ptr<at::Half>()
        );

    const __half* VPtr =
        reinterpret_cast<const __half*>(
            V.data_ptr<at::Half>()
        );

    __half* OPtr =
        reinterpret_cast<__half*>(
            O.data_ptr<at::Half>()
        );


    // 第7步：计算 Attention Score 缩放系数

    // scale = 1 / sqrt(D)
    // 当 D=64 时，scale=0.125
    // 在 CPU 端计算一次，避免 GPU 线程重复计算
    const float scale =
        1.0f / std::sqrt(
            static_cast<float>(D)
        );


    // 第8步：启动融合 Attention Kernel

    prefillAttentionV1Kernel
        <<<static_cast<int>(gridSize),
           BLOCK_SIZE,
           0,
           stream>>>(
            QPtr,
            KPtr,
            VPtr,
            OPtr,
            H_Q,
            H_KV,
            S,
            GROUP_SIZE,
            scale,
            causal
        );

    // 检查 Kernel 启动错误
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return O;
}