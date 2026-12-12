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
#include <cstddef>
#include <limits>

namespace {

constexpr int HEAD_DIM = 64;
constexpr int Q_TILE = 64;
constexpr int KV_TILE = 32;

// MMA 指令形状
constexpr int MMA_M = 16;
constexpr int MMA_N = 8;
constexpr int MMA_K = 16;

// Block 和 Warp 参数
constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int BLOCK_SIZE = 128;

constexpr int WARP_Q_ROWS = 16;
constexpr int GROUP_THREADS = 4;

// 共享内存 Padding
constexpr int SMEM_HEAD_STRIDE = 72;

// 128-bit 向量化搬运
constexpr int VECTOR_SIZE = 8;
constexpr int VECTORS_PER_ROW = 8;

// KV 双缓冲
constexpr int BUFFER_COUNT = 2;

// Fragment 数量
constexpr int SCORE_FRAGMENTS = KV_TILE / MMA_N;
constexpr int OUTPUT_FRAGMENTS = HEAD_DIM / MMA_N;
constexpr int QK_STAGES = HEAD_DIM / MMA_K;
constexpr int PV_STAGES = KV_TILE / MMA_K;

constexpr float SOFTMAX_SCALE = 0.125f;

constexpr unsigned int FULL_MASK = 0xffffffffu;


// ============================================================
// 1. Fragment 数据结构
// ============================================================

// MMA A Fragment：16×16
// 每线程持有 8 个 FP16 元素
struct FragmentA {
    uint32_t x[4];
};

// MMA B Fragment：16×8
// 每线程持有 4 个 FP16 元素
struct FragmentB {
    uint32_t x[2];
};

// MMA C/D Fragment：16×8
// 每线程持有 4 个 FP32 元素
struct FragmentC {
    float x[4];
};


// ============================================================
// 2. Global Memory -> Shared Memory 搬运
// ============================================================

__device__ __forceinline__
void copyVector8(
    __half* dst,
    const __half* src,
    bool aligned
) {
    if (aligned) {
        *reinterpret_cast<uint4*>(dst) =
            *reinterpret_cast<const uint4*>(src);
    } else {
        // 非对齐地址使用标量搬运
        #pragma unroll
        for (int i = 0; i < VECTOR_SIZE; ++i) {
            dst[i] = src[i];
        }
    }
}


__device__ __forceinline__
void clearVector8(__half* dst) {
    *reinterpret_cast<uint4*>(dst) =
        make_uint4(0, 0, 0, 0);
}


__device__ __forceinline__
void copyVector8Async(
    __half* dst,
    const __half* src,
    bool aligned
) {
    if (aligned) {

        const uint32_t smemAddr =
            static_cast<uint32_t>(
                __cvta_generic_to_shared(dst)
            );

        // 每条指令搬运 16 字节
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\n"
            :
            : "r"(smemAddr), "l"(src)
            : "memory"
        );

    } else {

        // 非对齐地址退回同步标量搬运
        #pragma unroll
        for (int i = 0; i < VECTOR_SIZE; ++i) {
            dst[i] = src[i];
        }
    }
}


__device__ __forceinline__
void commitAsyncGroup() {
    asm volatile(
        "cp.async.commit_group;\n"
        :
        :
        : "memory"
    );
}


__device__ __forceinline__
void waitAsyncGroup() {
    asm volatile(
        "cp.async.wait_group 0;\n"
        :
        :
        : "memory"
    );
}


// ============================================================
// 3. KV Tile 异步预取
// ============================================================

__device__ __forceinline__
void prefetchKVTile(
    __half* sK,
    __half* sV,
    const __half* K,
    const __half* V,
    int kvStart,
    int seqLen,
    bool kAligned,
    bool vAligned,
    int tid
) {
    constexpr int TOTAL_VECTORS =
        KV_TILE * VECTORS_PER_ROW;

    for (
        int vectorId = tid;
        vectorId < TOTAL_VECTORS;
        vectorId += BLOCK_SIZE
    ) {
        const int row =
            vectorId / VECTORS_PER_ROW;

        const int col =
            (vectorId % VECTORS_PER_ROW) * VECTOR_SIZE;

        const int globalRow = kvStart + row;

        __half* dstK =
            sK + row * SMEM_HEAD_STRIDE + col;

        __half* dstV =
            sV + row * SMEM_HEAD_STRIDE + col;

        if (globalRow < seqLen) {

            const int64_t offset =
                static_cast<int64_t>(globalRow) *
                HEAD_DIM + col;

            copyVector8Async(
                dstK,
                K + offset,
                kAligned
            );

            copyVector8Async(
                dstV,
                V + offset,
                vAligned
            );

        } else {

            // 无效 KV 行清零
            clearVector8(dstK);
            clearVector8(dstV);
        }
    }

    commitAsyncGroup();
}


// ============================================================
// 4. LDMATRIX：加载 MMA A Fragment
// ============================================================

__device__ __forceinline__
FragmentA loadFragmentA(
    const __half* smem,
    int laneId
) {
    FragmentA frag;

    // 4 个 8×8 矩阵的加载顺序：
    //
    // 0：左上
    // 1：左下
    // 2：右上
    // 3：右下
    //
    // 对应 MMA A Fragment 的寄存器顺序

    const int row = laneId % 16;
    const int col = (laneId / 16) * 8;

    const __half* ptr =
        smem + row * SMEM_HEAD_STRIDE + col;

    const uint32_t smemAddr =
        static_cast<uint32_t>(
            __cvta_generic_to_shared(ptr)
        );

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0, %1, %2, %3}, [%4];\n"
        : "=r"(frag.x[0]),
          "=r"(frag.x[1]),
          "=r"(frag.x[2]),
          "=r"(frag.x[3])
        : "r"(smemAddr)
        : "memory"
    );

    return frag;
}


// ============================================================
// 5. LDMATRIX：加载 QK^T 的 B Fragment
// ============================================================

__device__ __forceinline__
FragmentB loadFragmentBK(
    const __half* smem,
    int laneId
) {
    FragmentB frag;

    // K 在共享内存中的布局为 [KV_TILE][HEAD_DIM]
    //
    // QK^T 中的 B 矩阵为 K^T
    // 因此直接使用非 trans 的 ldmatrix.x2
    // 即可得到 MMA 所需的 B Fragment

    const int row = laneId % 8;
    const int col = ((laneId % 16) / 8) * 8;

    const __half* ptr =
        smem + row * SMEM_HEAD_STRIDE + col;

    const uint32_t smemAddr =
        static_cast<uint32_t>(
            __cvta_generic_to_shared(ptr)
        );

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 "
        "{%0, %1}, [%2];\n"
        : "=r"(frag.x[0]),
          "=r"(frag.x[1])
        : "r"(smemAddr)
        : "memory"
    );

    return frag;
}


// ============================================================
// 6. LDMATRIX：加载 PV 的 B Fragment
// ============================================================

__device__ __forceinline__
FragmentB loadFragmentBV(
    const __half* smem,
    int laneId
) {
    FragmentB frag;

    // V 在共享内存中的布局为 [KV_TILE][HEAD_DIM]
    //
    // PV 中的 B 矩阵为 V
    // 使用 ldmatrix.x2.trans 将行主序数据
    // 转换为 MMA B Fragment 所需的寄存器布局

    const int row = laneId % 16;

    const __half* ptr =
        smem + row * SMEM_HEAD_STRIDE;

    const uint32_t smemAddr =
        static_cast<uint32_t>(
            __cvta_generic_to_shared(ptr)
        );

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 "
        "{%0, %1}, [%2];\n"
        : "=r"(frag.x[0]),
          "=r"(frag.x[1])
        : "r"(smemAddr)
        : "memory"
    );

    return frag;
}


// ============================================================
// 7. MMA Tensor Core 计算
// ============================================================

__device__ __forceinline__
void mmaSync(
    FragmentC& c,
    const FragmentA& a,
    const FragmentB& b
) {
    // C = A × B + C
    //
    // A：16×16，FP16
    // B：16×8，FP16
    // C：16×8，FP32

    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col."
        "f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"

        : "+f"(c.x[0]),
          "+f"(c.x[1]),
          "+f"(c.x[2]),
          "+f"(c.x[3])

        : "r"(a.x[0]),
          "r"(a.x[1]),
          "r"(a.x[2]),
          "r"(a.x[3]),
          "r"(b.x[0]),
          "r"(b.x[1])
    );
}


__device__ __forceinline__
void clearFragmentC(FragmentC& frag) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        frag.x[i] = 0.0f;
    }
}


// ============================================================
// 8. 四线程子组归约
// ============================================================

__device__ __forceinline__
float groupReduceMax(float value) {

    #pragma unroll
    for (
        int offset = GROUP_THREADS / 2;
        offset > 0;
        offset /= 2
    ) {
        value = fmaxf(
            value,
            __shfl_xor_sync(
                FULL_MASK,
                value,
                offset,
                GROUP_THREADS
            )
        );
    }

    return value;
}


__device__ __forceinline__
float groupReduceSum(float value) {

    #pragma unroll
    for (
        int offset = GROUP_THREADS / 2;
        offset > 0;
        offset /= 2
    ) {
        value += __shfl_xor_sync(
            FULL_MASK,
            value,
            offset,
            GROUP_THREADS
        );
    }

    return value;
}


// ============================================================
// 9. FP32 -> FP16 寄存器打包
// ============================================================

__device__ __forceinline__
uint32_t packHalf2(
    float value0,
    float value1
) {
    const __half h0 = __float2half_rn(value0);
    const __half h1 = __float2half_rn(value1);

    const uint32_t low =
        static_cast<uint32_t>(
            __half_as_ushort(h0)
        );

    const uint32_t high =
        static_cast<uint32_t>(
            __half_as_ushort(h1)
        );

    return low | (high << 16);
}


// ============================================================
// 10. Score Fragment -> PV A Fragment
// ============================================================

__device__ __forceinline__
FragmentA packProbabilityFragment(
    const FragmentC& left,
    const FragmentC& right
) {
    FragmentA frag;

    // left：16×8，列 0～7
    // right：16×8，列 8～15
    //
    // 根据 PTX 官方 Fragment 映射：
    //
    // A0：左半部分，上方 Q 行
    // A1：左半部分，下方 Q 行
    // A2：右半部分，上方 Q 行
    // A3：右半部分，下方 Q 行
    //
    // 每个 Lane 直接打包自己的元素
    // 无需共享内存和额外的数据重排

    frag.x[0] = packHalf2(
        left.x[0],
        left.x[1]
    );

    frag.x[1] = packHalf2(
        left.x[2],
        left.x[3]
    );

    frag.x[2] = packHalf2(
        right.x[0],
        right.x[1]
    );

    frag.x[3] = packHalf2(
        right.x[2],
        right.x[3]
    );

    return frag;
}


// ============================================================
// 11. Prefill Attention V8 Kernel
// ============================================================

__global__
void prefillAttentionV8Kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ O,
    int seqLen,
    int numQHeads,
    int numKVHeads,
    int gqaGroupSize,
    bool causal
) {
    const int tid = threadIdx.x;
    const int warpId = tid / WARP_SIZE;
    const int laneId = tid % WARP_SIZE;

    const int groupId = laneId / GROUP_THREADS;
    const int threadId = laneId % GROUP_THREADS;

    const int qTileId = blockIdx.x;
    const int qHead = blockIdx.y;
    const int batchId = blockIdx.z;

    const int kvHead = qHead / gqaGroupSize;

    const int qStart = qTileId * Q_TILE;

    const int warpQStart =
        warpId * WARP_Q_ROWS;

    // 每个 Lane 持有两行 Q 的计算结果
    const int qRow0 =
        qStart + warpQStart + groupId;

    const int qRow1 =
        qRow0 + 8;


    // --------------------------------------------------------
    // 11.1 BHSD 张量地址计算
    // --------------------------------------------------------

    const int64_t qHeadOffset =
        (
            static_cast<int64_t>(batchId) *
            numQHeads + qHead
        ) * seqLen * HEAD_DIM;

    const int64_t kvHeadOffset =
        (
            static_cast<int64_t>(batchId) *
            numKVHeads + kvHead
        ) * seqLen * HEAD_DIM;

    const __half* qPtr = Q + qHeadOffset;
    const __half* kPtr = K + kvHeadOffset;
    const __half* vPtr = V + kvHeadOffset;

    __half* oPtr = O + qHeadOffset;

    const bool qAligned =
        (reinterpret_cast<uintptr_t>(qPtr) % 16) == 0;

    const bool kAligned =
        (reinterpret_cast<uintptr_t>(kPtr) % 16) == 0;

    const bool vAligned =
        (reinterpret_cast<uintptr_t>(vPtr) % 16) == 0;


    // --------------------------------------------------------
    // 11.2 共享内存
    // --------------------------------------------------------

    __shared__ __align__(32)
        __half sQ[Q_TILE][SMEM_HEAD_STRIDE];

    __shared__ __align__(32)
        __half sK[BUFFER_COUNT][KV_TILE][SMEM_HEAD_STRIDE];

    __shared__ __align__(32)
        __half sV[BUFFER_COUNT][KV_TILE][SMEM_HEAD_STRIDE];

    // V8 完全取消 sP 和 sTile
    //
    // sQ：9216 B
    // sK：9216 B
    // sV：9216 B
    //
    // 合计：27648 B


    // --------------------------------------------------------
    // 11.3 加载 Q Tile
    // --------------------------------------------------------

    constexpr int Q_TOTAL_VECTORS =
        Q_TILE * VECTORS_PER_ROW;

    for (
        int vectorId = tid;
        vectorId < Q_TOTAL_VECTORS;
        vectorId += BLOCK_SIZE
    ) {
        const int row =
            vectorId / VECTORS_PER_ROW;

        const int col =
            (vectorId % VECTORS_PER_ROW) * VECTOR_SIZE;

        const int globalRow = qStart + row;

        __half* dst = &sQ[row][col];

        if (globalRow < seqLen) {

            const int64_t offset =
                static_cast<int64_t>(globalRow) *
                HEAD_DIM + col;

            copyVector8(
                dst,
                qPtr + offset,
                qAligned
            );

        } else {

            clearVector8(dst);
        }
    }


    // --------------------------------------------------------
    // 11.4 初始化 Online Softmax 状态
    // --------------------------------------------------------

    float m0 = -CUDART_INF_F;
    float m1 = -CUDART_INF_F;

    float l0 = 0.0f;
    float l1 = 0.0f;

    // 每个 Warp 负责 16×64 的输出
    // 共 8 个 16×8 Fragment
    //
    // 每线程持有 8×4 = 32 个 FP32 累加元素

    FragmentC output[OUTPUT_FRAGMENTS];

    #pragma unroll
    for (int i = 0; i < OUTPUT_FRAGMENTS; ++i) {
        clearFragmentC(output[i]);
    }


    // --------------------------------------------------------
    // 11.5 确定 KV Tile 数量
    // --------------------------------------------------------

    int kvTileCount =
        (seqLen + KV_TILE - 1) / KV_TILE;

    if (causal) {

        // 整个 Q Tile 都无法访问的未来 KV Tile
        // 不参与计算

        const int qEnd =
            min(qStart + Q_TILE, seqLen);

        const int causalTileCount =
            (qEnd + KV_TILE - 1) / KV_TILE;

        kvTileCount =
            min(kvTileCount, causalTileCount);
    }


    // --------------------------------------------------------
    // 11.6 预取第一个 KV Tile
    // --------------------------------------------------------

    prefetchKVTile(
        &sK[0][0][0],
        &sV[0][0][0],
        kPtr,
        vPtr,
        0,
        seqLen,
        kAligned,
        vAligned,
        tid
    );

    waitAsyncGroup();

    // 确保 Q 和第一个 KV Tile 全部加载完成
    __syncthreads();


    // --------------------------------------------------------
    // 11.7 Attention 主循环
    // --------------------------------------------------------

    for (
        int kvTileId = 0;
        kvTileId < kvTileCount;
        ++kvTileId
    ) {
        const int bufferId =
            kvTileId % BUFFER_COUNT;

        const int nextBufferId =
            (kvTileId + 1) % BUFFER_COUNT;

        const int kvStart =
            kvTileId * KV_TILE;


        // ====================================================
        // A. 异步预取下一个 KV Tile
        // ====================================================

        if (kvTileId + 1 < kvTileCount) {

            prefetchKVTile(
                &sK[nextBufferId][0][0],
                &sV[nextBufferId][0][0],
                kPtr,
                vPtr,
                kvStart + KV_TILE,
                seqLen,
                kAligned,
                vAligned,
                tid
            );
        }


        // ====================================================
        // B. QK^T：计算 16×32 Score
        // ====================================================

        FragmentC score[SCORE_FRAGMENTS];

        #pragma unroll
        for (int n = 0; n < SCORE_FRAGMENTS; ++n) {
            clearFragmentC(score[n]);
        }

        // HEAD_DIM=64
        // 沿 K 方向执行 4 个 MMA Stage

        #pragma unroll
        for (int k = 0; k < QK_STAGES; ++k) {

            const FragmentA fragQ =
                loadFragmentA(
                    &sQ[warpQStart][k * MMA_K],
                    laneId
                );

            // 当前 Q Fragment 被 4 个 Score Fragment 复用

            #pragma unroll
            for (
                int n = 0;
                n < SCORE_FRAGMENTS;
                ++n
            ) {
                const FragmentB fragK =
                    loadFragmentBK(
                        &sK[bufferId]
                           [n * MMA_N]
                           [k * MMA_K],
                        laneId
                    );

                mmaSync(
                    score[n],
                    fragQ,
                    fragK
                );
            }
        }


        // ====================================================
        // C. Scale + Causal Mask + 局部最大值
        // ====================================================

        float localMax0 = -CUDART_INF_F;
        float localMax1 = -CUDART_INF_F;

        #pragma unroll
        for (
            int n = 0;
            n < SCORE_FRAGMENTS;
            ++n
        ) {
            const int kvCol0 =
                kvStart +
                n * MMA_N +
                threadId * 2;

            const int kvCol1 = kvCol0 + 1;

            const bool valid00 =
                qRow0 < seqLen &&
                kvCol0 < seqLen &&
                (!causal || kvCol0 <= qRow0);

            const bool valid01 =
                qRow0 < seqLen &&
                kvCol1 < seqLen &&
                (!causal || kvCol1 <= qRow0);

            const bool valid10 =
                qRow1 < seqLen &&
                kvCol0 < seqLen &&
                (!causal || kvCol0 <= qRow1);

            const bool valid11 =
                qRow1 < seqLen &&
                kvCol1 < seqLen &&
                (!causal || kvCol1 <= qRow1);

            score[n].x[0] =
                valid00
                ? score[n].x[0] * SOFTMAX_SCALE
                : -CUDART_INF_F;

            score[n].x[1] =
                valid01
                ? score[n].x[1] * SOFTMAX_SCALE
                : -CUDART_INF_F;

            score[n].x[2] =
                valid10
                ? score[n].x[2] * SOFTMAX_SCALE
                : -CUDART_INF_F;

            score[n].x[3] =
                valid11
                ? score[n].x[3] * SOFTMAX_SCALE
                : -CUDART_INF_F;

            localMax0 = fmaxf(
                localMax0,
                fmaxf(
                    score[n].x[0],
                    score[n].x[1]
                )
            );

            localMax1 = fmaxf(
                localMax1,
                fmaxf(
                    score[n].x[2],
                    score[n].x[3]
                )
            );
        }


        // ====================================================
        // D. Online Softmax：更新最大值
        // ====================================================

        // 每 4 个连续 Lane 共同负责两行 Q

        const float tileMax0 =
            groupReduceMax(localMax0);

        const float tileMax1 =
            groupReduceMax(localMax1);

        const float newM0 =
            fmaxf(m0, tileMax0);

        const float newM1 =
            fmaxf(m1, tileMax1);

        // 历史输出缩放系数
        //
        // 首次计算时 m 为负无穷
        // 此时历史输出权重为 0

        const float alpha0 =
            (m0 == -CUDART_INF_F)
            ? 0.0f
            : __expf(m0 - newM0);

        const float alpha1 =
            (m1 == -CUDART_INF_F)
            ? 0.0f
            : __expf(m1 - newM1);

        // 避免完全无效的 Q 行产生 -inf - (-inf)

        const float safeM0 =
            (newM0 == -CUDART_INF_F)
            ? 0.0f
            : newM0;

        const float safeM1 =
            (newM1 == -CUDART_INF_F)
            ? 0.0f
            : newM1;


        // ====================================================
        // E. 寄存器级指数计算
        // ====================================================

        float localSum0 = 0.0f;
        float localSum1 = 0.0f;

        #pragma unroll
        for (
            int n = 0;
            n < SCORE_FRAGMENTS;
            ++n
        ) {
            // 直接覆盖 Score Fragment
            // 不创建额外的共享内存 P 矩阵

            score[n].x[0] =
                __expf(score[n].x[0] - safeM0);

            score[n].x[1] =
                __expf(score[n].x[1] - safeM0);

            score[n].x[2] =
                __expf(score[n].x[2] - safeM1);

            score[n].x[3] =
                __expf(score[n].x[3] - safeM1);

            localSum0 +=
                score[n].x[0] +
                score[n].x[1];

            localSum1 +=
                score[n].x[2] +
                score[n].x[3];
        }

        const float tileSum0 =
            groupReduceSum(localSum0);

        const float tileSum1 =
            groupReduceSum(localSum1);

        // 更新 Softmax 分母

        l0 = alpha0 * l0 + tileSum0;
        l1 = alpha1 * l1 + tileSum1;

        m0 = newM0;
        m1 = newM1;


        // ====================================================
        // F. Probability Fragment 寄存器打包
        // ====================================================

        FragmentA probability[PV_STAGES];

        #pragma unroll
        for (int k = 0; k < PV_STAGES; ++k) {

            probability[k] =
                packProbabilityFragment(
                    score[k * 2],
                    score[k * 2 + 1]
                );
        }


        // ====================================================
        // G. 缩放历史输出
        // ====================================================

        #pragma unroll
        for (
            int n = 0;
            n < OUTPUT_FRAGMENTS;
            ++n
        ) {
            output[n].x[0] *= alpha0;
            output[n].x[1] *= alpha0;

            output[n].x[2] *= alpha1;
            output[n].x[3] *= alpha1;
        }


        // ====================================================
        // H. PV：直接累加到历史输出 Fragment
        // ====================================================

        // P：16×32
        // V：32×64
        // O：16×64
        //
        // K 方向：2 个 MMA Stage
        // N 方向：8 个 MMA Fragment
        //
        // output = alpha × output + P × V

        #pragma unroll
        for (int k = 0; k < PV_STAGES; ++k) {

            #pragma unroll
            for (
                int n = 0;
                n < OUTPUT_FRAGMENTS;
                ++n
            ) {
                const FragmentB fragV =
                    loadFragmentBV(
                        &sV[bufferId]
                           [k * MMA_K]
                           [n * MMA_N],
                        laneId
                    );

                mmaSync(
                    output[n],
                    probability[k],
                    fragV
                );
            }
        }


        // ====================================================
        // I. KV 双缓冲切换
        // ====================================================

        if (kvTileId + 1 < kvTileCount) {

            // 等待当前线程的异步搬运完成
            waitAsyncGroup();

            // 确保所有线程的 KV 搬运完成
            // 同时确保所有 Warp 已完成当前缓冲区的读取
            __syncthreads();
        }
    }


    // --------------------------------------------------------
    // 11.8 最终归一化
    // --------------------------------------------------------

    const float invL0 =
        (l0 > 0.0f)
        ? 1.0f / l0
        : 0.0f;

    const float invL1 =
        (l1 > 0.0f)
        ? 1.0f / l1
        : 0.0f;


    // --------------------------------------------------------
    // 11.9 输出写回 Global Memory
    // --------------------------------------------------------

    #pragma unroll
    for (
        int n = 0;
        n < OUTPUT_FRAGMENTS;
        ++n
    ) {
        const int col0 =
            n * MMA_N + threadId * 2;

        const int col1 = col0 + 1;

        if (qRow0 < seqLen) {

            const int64_t offset =
                static_cast<int64_t>(qRow0) *
                HEAD_DIM;

            oPtr[offset + col0] =
                __float2half_rn(
                    output[n].x[0] * invL0
                );

            oPtr[offset + col1] =
                __float2half_rn(
                    output[n].x[1] * invL0
                );
        }

        if (qRow1 < seqLen) {

            const int64_t offset =
                static_cast<int64_t>(qRow1) *
                HEAD_DIM;

            oPtr[offset + col0] =
                __float2half_rn(
                    output[n].x[2] * invL1
                );

            oPtr[offset + col1] =
                __float2half_rn(
                    output[n].x[3] * invL1
                );
        }
    }
}

}  // namespace


// ============================================================
// 12. PyTorch C++ 接口
// ============================================================

at::Tensor prefillAttentionV8(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    bool causal
) {
    // --------------------------------------------------------
    // 输入检查
    // --------------------------------------------------------

    TORCH_CHECK(
        Q.is_cuda() && K.is_cuda() && V.is_cuda(),
        "Q, K and V must be CUDA tensors"
    );

    TORCH_CHECK(
        Q.device() == K.device() &&
        Q.device() == V.device(),
        "Q, K and V must be on the same CUDA device"
    );

    TORCH_CHECK(
        Q.scalar_type() == at::kHalf &&
        K.scalar_type() == at::kHalf &&
        V.scalar_type() == at::kHalf,
        "Q, K and V must have FP16 dtype"
    );

    TORCH_CHECK(
        Q.dim() == 4 &&
        K.dim() == 4 &&
        V.dim() == 4,
        "Q, K and V must be 4-dimensional tensors"
    );

    TORCH_CHECK(
        Q.is_contiguous() &&
        K.is_contiguous() &&
        V.is_contiguous(),
        "Q, K and V must be contiguous"
    );

    TORCH_CHECK(
        Q.size(0) == K.size(0) &&
        Q.size(0) == V.size(0),
        "Batch sizes must match"
    );

    TORCH_CHECK(
        K.sizes() == V.sizes(),
        "K and V must have identical shapes"
    );

    TORCH_CHECK(
        Q.size(2) == K.size(2),
        "Q, K and V sequence lengths must match"
    );

    TORCH_CHECK(
        Q.size(3) == HEAD_DIM &&
        K.size(3) == HEAD_DIM &&
        V.size(3) == HEAD_DIM,
        "Head dimension must be 64"
    );

    const int64_t batchSize64 = Q.size(0);
    const int64_t numQHeads64 = Q.size(1);
    const int64_t numKVHeads64 = K.size(1);
    const int64_t seqLen64 = Q.size(2);

    TORCH_CHECK(
        batchSize64 > 0 &&
        numQHeads64 > 0 &&
        numKVHeads64 > 0 &&
        seqLen64 > 0,
        "Tensor dimensions must be positive"
    );

    TORCH_CHECK(
        numQHeads64 % numKVHeads64 == 0,
        "Number of Q heads must be divisible by KV heads"
    );

    TORCH_CHECK(
        batchSize64 <= 65535 &&
        numQHeads64 <= 65535,
        "Batch size or Q head count exceeds grid limits"
    );

    TORCH_CHECK(
        seqLen64 <=
        std::numeric_limits<int>::max() - Q_TILE,
        "Sequence length is too large"
    );

    const int batchSize =
        static_cast<int>(batchSize64);

    const int numQHeads =
        static_cast<int>(numQHeads64);

    const int numKVHeads =
        static_cast<int>(numKVHeads64);

    const int seqLen =
        static_cast<int>(seqLen64);

    const int gqaGroupSize =
        numQHeads / numKVHeads;


    // --------------------------------------------------------
    // CUDA Device 和 Stream
    // --------------------------------------------------------

    const c10::cuda::CUDAGuard deviceGuard(
        Q.device()
    );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            Q.get_device()
        ).stream();


    // --------------------------------------------------------
    // 创建输出张量
    // --------------------------------------------------------

    at::Tensor O = at::empty(
        Q.sizes(),
        Q.options()
    );

    const __half* qPtr =
        reinterpret_cast<const __half*>(
            Q.data_ptr<c10::Half>()
        );

    const __half* kPtr =
        reinterpret_cast<const __half*>(
            K.data_ptr<c10::Half>()
        );

    const __half* vPtr =
        reinterpret_cast<const __half*>(
            V.data_ptr<c10::Half>()
        );

    __half* oPtr =
        reinterpret_cast<__half*>(
            O.data_ptr<c10::Half>()
        );


    // --------------------------------------------------------
    // Grid 和 Block 配置
    // --------------------------------------------------------

    const int qTileCount =
        (seqLen + Q_TILE - 1) / Q_TILE;

    const dim3 grid(
        qTileCount,
        numQHeads,
        batchSize
    );

    const dim3 block(BLOCK_SIZE);


    // --------------------------------------------------------
    // 启动 Kernel
    // --------------------------------------------------------

    prefillAttentionV8Kernel<<<
        grid,
        block,
        0,
        stream
    >>>(
        qPtr,
        kPtr,
        vPtr,
        oPtr,
        seqLen,
        numQHeads,
        numKVHeads,
        gqaGroupSize,
        causal
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return O;
}