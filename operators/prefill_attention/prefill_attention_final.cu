#include <ATen/ATen.h>

#include <cstdint>


// ============================================================
// 1. 声明模板化 Attention 接口
// ============================================================

at::Tensor prefillAttentionTune(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    bool causal,
    int64_t configId
);


namespace {


// ============================================================
// 2. 最终参数配置
// ============================================================

// 配置 A：Q64 / KV32 / W4 / B2
constexpr int64_t CONFIG_A = 0;

// 配置 C：Q32 / KV32 / W2 / B2
constexpr int64_t CONFIG_C = 2;

// 配置 D：Q32 / KV16 / W2 / B2
constexpr int64_t CONFIG_D = 3;

// 配置 E：Q64 / KV16 / W4 / B2
constexpr int64_t CONFIG_E = 4;


// ============================================================
// 3. Qwen2.5-0.5B Attention 参数
// ============================================================

constexpr int TARGET_BATCH_SIZE = 1;
constexpr int TARGET_Q_HEADS = 14;
constexpr int TARGET_KV_HEADS = 2;
constexpr int TARGET_HEAD_DIM = 64;


// ============================================================
// 4. Shape Dispatch（形状分发）
// ============================================================

int64_t selectPrefillConfig(
    const at::Tensor& Q,
    const at::Tensor& K,
    bool causal
) {
    // 非法维度交由 Tune 接口统一检查

    if (Q.dim() != 4 || K.dim() != 4) {
        return CONFIG_A;
    }

    // Non-Causal Attention 使用通用配置

    if (!causal) {
        return CONFIG_A;
    }

    const int64_t batchSize = Q.size(0);
    const int64_t numQHeads = Q.size(1);
    const int64_t numKVHeads = K.size(1);
    const int64_t seqLen = Q.size(2);
    const int64_t headDim = Q.size(3);

    // 非目标模型形状使用通用配置

    if (
        batchSize != TARGET_BATCH_SIZE ||
        numQHeads != TARGET_Q_HEADS ||
        numKVHeads != TARGET_KV_HEADS ||
        headDim != TARGET_HEAD_DIM
    ) {
        return CONFIG_A;
    }

    if (seqLen <= 0) {
        return CONFIG_A;
    }


    // --------------------------------------------------------
    // 4.1 极短序列及 S=32
    //
    // Q_TILE = 64
    // KV_TILE = 16
    // WARPS = 4
    // --------------------------------------------------------

    if (seqLen <= 16 || seqLen == 32) {
        return CONFIG_E;
    }


    // --------------------------------------------------------
    // 4.2 短序列
    //
    // Q_TILE = 32
    // KV_TILE = 16
    // WARPS = 2
    // --------------------------------------------------------

    if (seqLen >= 33 && seqLen <= 64) {
        return CONFIG_D;
    }


    // --------------------------------------------------------
    // 4.3 特定中等序列
    //
    // Q_TILE = 32
    // KV_TILE = 32
    // WARPS = 2
    //
    // 仅保留已经验证具有性能收益的形状
    // --------------------------------------------------------

    if (seqLen == 384 || seqLen == 512) {
        return CONFIG_C;
    }


    // --------------------------------------------------------
    // 4.4 通用配置
    //
    // Q_TILE = 64
    // KV_TILE = 32
    // WARPS = 4
    // --------------------------------------------------------

    return CONFIG_A;
}


}  // namespace


// ============================================================
// 5. Prefill Attention Final 接口
// ============================================================

at::Tensor prefillAttentionFinal(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    bool causal
) {
    const int64_t configId =
        selectPrefillConfig(
            Q,
            K,
            causal
        );

    // 复用已经完成验证的模板化 Kernel
    // 不增加额外的 CUDA Kernel Launch

    return prefillAttentionTune(
        Q,
        K,
        V,
        causal,
        configId
    );
}