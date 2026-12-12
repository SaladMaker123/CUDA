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

// 1 / sqrt(64) × log2(e)
constexpr float SOFTMAX_SCALE_LOG2 = 0.18033688011112042f;

constexpr unsigned int FULL_MASK = 0xffffffffu;


// ============================================================
// 1. Fragment 数据结构
// ============================================================

struct FragmentA {
    uint32_t x[4];
};

struct FragmentB {
    uint32_t x[2];
};

struct FragmentC {
    float x[4];
};


// ============================================================
// 2. Global Memory -> Shared Memory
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

        // 非对齐地址退回标量搬运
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

        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\n"
            :
            : "r"(smemAddr), "l"(src)
            : "memory"
        );

    } else {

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
            (vectorId % VECTORS_PER_ROW) *
            VECTOR_SIZE;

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

    // 4 个 8×8 矩阵：
    // 左上、左下、右上、右下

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

    // K 的物理布局为 [KV_TILE][HEAD_DIM]
    // QK^T 中直接使用非 trans 的 ldmatrix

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

    // V 为行主序，使用 ldmatrix.trans
    // 转换为 MMA B Fragment 布局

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
// 9. V9：以 2 为底的指数计算
// ============================================================

__device__ __forceinline__
float fastExp2(float value) {

    float result;

    asm(
        "ex2.approx.ftz.f32 %0, %1;\n"

        : "=f"(result)

        : "f"(value)
    );

    return result;
}


// ============================================================
// 10. V9：FP32 -> FP16x2 直接打包
// ============================================================

__device__ __forceinline__
uint32_t packHalf2(
    float value0,
    float value1
) {
    uint32_t result;

    // PTX 第一个输入写入高16位
    // PTX 第二个输入写入低16位
    //
    // value0 -> 低16位
    // value1 -> 高16位

    asm(
        "cvt.rn.f16x2.f32 %0, %1, %2;\n"

        : "=r"(result)

        : "f"(value1),
          "f"(value0)
    );

    return result;
}


// ============================================================
// 11. Score Fragment -> PV A Fragment
// ============================================================

__device__ __forceinline__
FragmentA packProbabilityFragment(
    const FragmentC& left,
    const FragmentC& right
) {
    FragmentA frag;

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
// 12. Prefill Attention V9 Kernel
// ============================================================

__global__
void prefillAttentionV9Kernel(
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

    // 当前 Warp 负责的全局 Q 行范围
    // warpQEnd 为右开区间

    const int warpQBegin =
        qStart + warpQStart;

    const int warpQEnd =
        warpQBegin + WARP_Q_ROWS;

    const int validWarpQEnd =
        min(warpQEnd, seqLen);

    // 每个 Lane 持有两行 Q 的结果

    const int qRow0 =
        warpQBegin + groupId;

    const int qRow1 =
        qRow0 + 8;

    const bool qRow0Valid = qRow0 < seqLen;
    const bool qRow1Valid = qRow1 < seqLen;

    const bool warpQFull =
        warpQEnd <= seqLen;

    const bool warpQValid =
        warpQBegin < seqLen;


    // --------------------------------------------------------
    // 12.1 BHSD 张量地址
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
    // 12.2 共享内存
    // --------------------------------------------------------

    __shared__ __align__(32)
        __half sQ[Q_TILE][SMEM_HEAD_STRIDE];

    __shared__ __align__(32)
        __half sK[BUFFER_COUNT][KV_TILE][SMEM_HEAD_STRIDE];

    __shared__ __align__(32)
        __half sV[BUFFER_COUNT][KV_TILE][SMEM_HEAD_STRIDE];

    // 总静态共享内存：27648 B
    // 保持 V8 的共享内存结构


    // --------------------------------------------------------
    // 12.3 加载 Q Tile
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
            (vectorId % VECTORS_PER_ROW) *
            VECTOR_SIZE;

        const int globalRow =
            qStart + row;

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
    // 12.4 初始化 Online Softmax
    // --------------------------------------------------------

    // V9 的最大值统一保存在 log2 缩放后的空间

    float m0 = -CUDART_INF_F;
    float m1 = -CUDART_INF_F;

    float l0 = 0.0f;
    float l1 = 0.0f;

    FragmentC output[OUTPUT_FRAGMENTS];

    #pragma unroll
    for (int n = 0; n < OUTPUT_FRAGMENTS; ++n) {
        clearFragmentC(output[n]);
    }


    // --------------------------------------------------------
    // 12.5 确定 KV Tile 数量
    // --------------------------------------------------------

    int kvTileCount =
        (seqLen + KV_TILE - 1) / KV_TILE;

    if (causal) {

        const int qEnd =
            min(qStart + Q_TILE, seqLen);

        const int causalTileCount =
            (qEnd + KV_TILE - 1) / KV_TILE;

        kvTileCount =
            min(kvTileCount, causalTileCount);
    }


    // --------------------------------------------------------
    // 12.6 预取第一个 KV Tile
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

    __syncthreads();


    // --------------------------------------------------------
    // 12.7 Attention 主循环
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

        const int kvEnd =
            kvStart + KV_TILE;


        // ====================================================
        // A. 异步预取下一个 KV Tile
        // ====================================================

        // 所有线程仍然参与 KV 数据搬运
        // 不能因为当前 Warp 无效而跳过预取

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
        // B. V9：判断当前 Warp 是否需要计算
        // ====================================================

        // 完全无效的情况：
        //
        // 1. 当前 Warp 没有任何有效 Q 行
        // 2. Causal 模式下，整个 KV Tile
        //    都位于该 Warp 最后一个有效 Q 行之后
        //
        // 此判断在同一个 Warp 内完全一致

        const bool warpHasWork =
            warpQValid &&
            (!causal || kvStart < validWarpQEnd);


        if (warpHasWork) {

            // ================================================
            // C. 判断是否为完全有效 Tile
            // ================================================

            const bool kvFull =
                kvEnd <= seqLen;

            // Causal 模式下：
            // 最大 KV 行号 <= 最小 Q 行号
            //
            // 此时整个 Warp 的 Score 均有效

            const bool fullTile =
                warpQFull &&
                kvFull &&
                (
                    !causal ||
                    kvEnd - 1 <= warpQBegin
                );


            // ================================================
            // D. QK^T：计算 16×32 Score
            // ================================================

            FragmentC score[SCORE_FRAGMENTS];

            #pragma unroll
            for (
                int n = 0;
                n < SCORE_FRAGMENTS;
                ++n
            ) {
                clearFragmentC(score[n]);
            }

            #pragma unroll
            for (
                int k = 0;
                k < QK_STAGES;
                ++k
            ) {
                const FragmentA fragQ =
                    loadFragmentA(
                        &sQ[warpQStart][k * MMA_K],
                        laneId
                    );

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


            // ================================================
            // E. V9：完全有效 Tile 与边界 Tile 分离
            // ================================================

            float localMax0 = -CUDART_INF_F;
            float localMax1 = -CUDART_INF_F;

            if (fullTile) {

                // --------------------------------------------
                // 快速路径
                //
                // 所有 Score 都有效
                // 不执行逐元素边界和 Causal Mask 判断
                // --------------------------------------------

                #pragma unroll
                for (
                    int n = 0;
                    n < SCORE_FRAGMENTS;
                    ++n
                ) {
                    score[n].x[0] *= SOFTMAX_SCALE_LOG2;
                    score[n].x[1] *= SOFTMAX_SCALE_LOG2;
                    score[n].x[2] *= SOFTMAX_SCALE_LOG2;
                    score[n].x[3] *= SOFTMAX_SCALE_LOG2;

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

            } else {

                // --------------------------------------------
                // 边界路径
                //
                // 仅在 Q 边界、KV 边界或 Causal 边界
                // 执行逐元素 Mask 判断
                // --------------------------------------------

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

                    const int kvCol1 =
                        kvCol0 + 1;

                    const bool kvCol0Valid =
                        kvCol0 < seqLen;

                    const bool kvCol1Valid =
                        kvCol1 < seqLen;

                    const bool valid00 =
                        qRow0Valid &&
                        kvCol0Valid &&
                        (!causal || kvCol0 <= qRow0);

                    const bool valid01 =
                        qRow0Valid &&
                        kvCol1Valid &&
                        (!causal || kvCol1 <= qRow0);

                    const bool valid10 =
                        qRow1Valid &&
                        kvCol0Valid &&
                        (!causal || kvCol0 <= qRow1);

                    const bool valid11 =
                        qRow1Valid &&
                        kvCol1Valid &&
                        (!causal || kvCol1 <= qRow1);

                    score[n].x[0] =
                        valid00
                        ? score[n].x[0] * SOFTMAX_SCALE_LOG2
                        : -CUDART_INF_F;

                    score[n].x[1] =
                        valid01
                        ? score[n].x[1] * SOFTMAX_SCALE_LOG2
                        : -CUDART_INF_F;

                    score[n].x[2] =
                        valid10
                        ? score[n].x[2] * SOFTMAX_SCALE_LOG2
                        : -CUDART_INF_F;

                    score[n].x[3] =
                        valid11
                        ? score[n].x[3] * SOFTMAX_SCALE_LOG2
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
            }


            // ================================================
            // F. Online Softmax 最大值更新
            // ================================================

            const float tileMax0 =
                groupReduceMax(localMax0);

            const float tileMax1 =
                groupReduceMax(localMax1);

            const float newM0 =
                fmaxf(m0, tileMax0);

            const float newM1 =
                fmaxf(m1, tileMax1);

            float safeM0 = newM0;
            float safeM1 = newM1;

            // 完全有效 Tile 不需要检查负无穷
            //
            // 边界 Tile 中可能存在完全无效的 Q 行
            // 防止 -inf - (-inf) 产生 NaN

            if (!fullTile) {

                safeM0 =
                    (newM0 == -CUDART_INF_F)
                    ? 0.0f
                    : newM0;

                safeM1 =
                    (newM1 == -CUDART_INF_F)
                    ? 0.0f
                    : newM1;
            }

            // fastExp2(-inf) = 0
            // 因此不再单独判断历史最大值是否为负无穷

            const float alpha0 =
                fastExp2(m0 - safeM0);

            const float alpha1 =
                fastExp2(m1 - safeM1);


            // ================================================
            // G. V9：以 2 为底计算指数权重
            // ================================================

            float localSum0 = 0.0f;
            float localSum1 = 0.0f;

            #pragma unroll
            for (
                int n = 0;
                n < SCORE_FRAGMENTS;
                ++n
            ) {
                score[n].x[0] =
                    fastExp2(score[n].x[0] - safeM0);

                score[n].x[1] =
                    fastExp2(score[n].x[1] - safeM0);

                score[n].x[2] =
                    fastExp2(score[n].x[2] - safeM1);

                score[n].x[3] =
                    fastExp2(score[n].x[3] - safeM1);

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

            // 使用 FMA 更新 Online Softmax 分母

            l0 = fmaf(alpha0, l0, tileSum0);
            l1 = fmaf(alpha1, l1, tileSum1);

            m0 = newM0;
            m1 = newM1;


            // ================================================
            // H. Probability Fragment 寄存器打包
            // ================================================

            FragmentA probability[PV_STAGES];

            #pragma unroll
            for (
                int k = 0;
                k < PV_STAGES;
                ++k
            ) {
                probability[k] =
                    packProbabilityFragment(
                        score[k * 2],
                        score[k * 2 + 1]
                    );
            }


            // ================================================
            // I. 缩放历史输出
            // ================================================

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


            // ================================================
            // J. PV：直接累加历史输出 Fragment
            // ================================================

            #pragma unroll
            for (
                int k = 0;
                k < PV_STAGES;
                ++k
            ) {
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
        }


        // ====================================================
        // K. KV 双缓冲切换
        // ====================================================

        // 必须位于 warpHasWork 分支外部
        //
        // 即使某个 Warp 跳过了当前 Tile 的计算，
        // 也必须参与 cp.async 等待和 Block 同步

        if (kvTileId + 1 < kvTileCount) {

            waitAsyncGroup();

            __syncthreads();
        }
    }


    // --------------------------------------------------------
    // 12.8 最终归一化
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
    // 12.9 输出写回 Global Memory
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

        if (qRow0Valid) {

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

        if (qRow1Valid) {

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
// 13. PyTorch C++ 接口
// ============================================================

at::Tensor prefillAttentionV9(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    bool causal
) {
    // --------------------------------------------------------
    // 输入检查
    // --------------------------------------------------------

    TORCH_CHECK(
        Q.is_cuda() &&
        K.is_cuda() &&
        V.is_cuda(),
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

    prefillAttentionV9Kernel<<<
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