# TASK010：Prefill Attention

## 1. 任务目标

面向 Qwen2.5-0.5B-Instruct 模型，实现并优化 FP16 Prefill Attention CUDA 算子。

## 2. 算子规格

| 参数 | 配置 |
|---|---|
| 数据类型 | FP16 |
| 累加精度 | FP32 |
| Head Dimension | 64 |
| Query Heads | 14 |
| KV Heads | 2 |
| GQA Group Size | 7 |
| 张量布局 | BHSD |
| Attention 模式 | Causal / Non-Causal |
| CUDA 架构 | SM120 |

支持 GQA、多 Batch、非对齐地址、非整 Tile 序列长度及 PyTorch 当前 CUDA Stream。

## 3. 优化版本

| 版本 | 优化内容 |
|---|---|
| V0 | cuBLAS 非融合 Attention 基线 |
| V1 | Online Softmax 与 Attention 算子融合 |
| V2 | Warp Shuffle 归约优化 |
| V3 | 多 Q 行计算与 KV 共享内存复用 |
| V4 | half2、128-bit 向量化访存及寄存器分块 |
| V5 | WMMA Tensor Core 加速 QKᵀ 和 PV |
| V5-B | Shared Memory Padding，降低 Bank 冲突 |
| V6 | cp.async 异步搬运与 KV 双缓冲 |
| V7 | Sliced-Q，重新划分 Warp 计算任务 |
| V8 | ldmatrix + mma.sync，寄存器级 Attention 融合 |
| V9 | Causal Mask 快速路径、exp2 指数计算与 FP16 打包优化 |
| Tune | Kernel 模板化与多配置参数搜索 |
| Final | 基于输入形状的自动参数分发 |

## 4. 核心优化

### Sliced-Q

每个 Warp 固定负责16行 Q，Block 内多个 Warp 共享 K、V Tile。

提高 KV 数据复用率，减少重复搬运和 Warp 间中间结果交换。

### Tensor Core 与寄存器级融合

使用底层 PTX 指令：

- ldmatrix.sync.aligned
- mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
- cvt.rn.f16x2.f32
- ex2.approx.ftz.f32

根据 MMA Fragment 的 Lane 与寄存器映射，实现：

- QKᵀ Score 寄存器级计算。
- 四线程子组 Online Softmax。
- Probability Fragment 直接打包。
- PV 直接累加至历史输出 Fragment。

取消中间 Score、Probability 和 PV 结果的共享内存中转。

相比 V7，V8 每个 Block 的静态共享内存由42 KiB降低至27 KiB，降幅35.71%。

### 异步数据搬运

使用16字节 cp.async 指令加载 K、V，并通过双缓冲重叠下一 Tile 搬运与当前 Tile 计算。

保留非对齐地址的标量搬运回退路径。

### 非矩阵乘法指令优化

区分完全有效、部分有效和完全无效的 Warp 计算区域：

- 完全有效区域取消逐元素 Mask 判断。
- 边界区域保留 Causal Mask。
- 完全无效区域跳过 MMA 计算。
- 使用以2为底的 Online Softmax。
- 使用 PTX 指令直接打包 FP16x2。

所有线程仍参与 KV 数据搬运及必要的 Block 同步。

## 5. Benchmark

测试环境：

- GPU：NVIDIA GeForce RTX 5070 Ti
- CUDA Toolkit：13.0.88
- PyTorch：2.9.1+cu130
- FlashInfer：0.7.6
- Nsight Compute：2025.2.0

测试形状：

- B = 1
- H_Q = 14
- H_KV = 2
- D = 64
- FP16
- Causal Attention
- L2 Flush = 192 MiB

### 5.1 历史版本性能

S = 4096，Warm Graph，单位：μs。

| 版本 | 耗时 |
|---|---:|
| V0 cuBLAS | 3448.992 |
| V1 | 43377.312 |
| V2 | 41575.584 |
| V3 | 14043.808 |
| V4 | 4593.312 |
| V5 | 2900.304 |
| V5-B | 1917.600 |
| V6 | 1843.872 |
| V7 | 898.208 |
| V8 | 550.560 |
| V9 | 456.352 |
| Final | 456.352 |

优化成果：

- 相比 V0 cuBLAS：7.56倍加速。
- 相比 V1：95.05倍加速。
- 相比 V7：1.97倍加速。
- V8 相比 V7：耗时降低38.70%。
- V9 相比 V8：耗时降低17.11%。

V0～V7 为历史实验记录，V8、V9 和 Final 数据来自对应 Benchmark CSV。

### 5.2 Final 完整性能

单位：μs。

| S | Warm Event | Warm Graph | Cold Event |
|---:|---:|---:|---:|
| 16 | 7.824 | 2.154 | 6.144 |
| 37 | 7.712 | 3.178 | 8.192 |
| 64 | 7.552 | 4.202 | 8.192 |
| 128 | 7.888 | 5.740 | 10.752 |
| 256 | 11.264 | 9.066 | 14.848 |
| 512 | 21.696 | 19.818 | 25.088 |
| 1024 | 48.272 | 45.524 | 51.200 |
| 2048 | 138.912 | 137.384 | 143.360 |
| 4096 | 455.536 | 456.352 | 460.800 |

Warm Event 和 Warm Graph 为热缓存测试，
Cold Event 在计时前执行 L2 Flush。

以上数据来自分发规则修正前的完整 Benchmark。
最终修正未改变表中9种序列长度所使用的 Kernel 配置。

### 5.3 成熟算子同环境对比

Warm Graph，单位：μs。

| S | Final | PyTorch SDPA | FlashInfer Native | FlashInfer BHSD |
|---:|---:|---:|---:|---:|
| 16 | 2.377 | 5.442 | 3.790 | 6.885 |
| 37 | 3.403 | 5.459 | 3.923 | 6.994 |
| 64 | 4.311 | 5.680 | 4.042 | 7.227 |
| 128 | 5.977 | 5.731 | 5.826 | 9.070 |
| 256 | 9.210 | 9.038 | 9.282 | 12.776 |
| 512 | 19.675 | 15.855 | 18.288 | 23.484 |
| 1024 | 45.386 | 54.442 | 52.824 | 60.380 |
| 2048 | 138.796 | 140.676 | 139.972 | 152.416 |
| 4096 | 460.512 | 425.728 | 427.232 | 450.256 |

FlashInfer Native 不包含布局转换开销，
FlashInfer BHSD 包含必要的输入输出布局转换。

PyTorch SDPA 使用自动后端选择。

S = 4096 时，Final 耗时相比：

- PyTorch SDPA：高8.17%。
- FlashInfer Native：高7.79%。
- FlashInfer BHSD：高2.28%。

在 S = 16、37、1024、2048 的测试形状下，
Final 快于本轮测试中的成熟算子接口。

对照实验与 Full Benchmark 采用独立计时脚本，
不同实验中的绝对耗时不直接混用。

## 6. 参数调优

基于 V9 实现 C++17 模板化 Kernel，
测试8组候选参数。

| 配置 | Q_TILE | KV_TILE | Warps | Buffers | Shared Memory |
|---|---:|---:|---:|---:|---:|
| A | 64 | 32 | 4 | 2 | 27 KiB |
| B | 16 | 32 | 1 | 2 | 20.25 KiB |
| C | 32 | 32 | 2 | 2 | 22.5 KiB |
| D | 32 | 16 | 2 | 2 | 13.5 KiB |
| E | 64 | 16 | 4 | 2 | 18 KiB |
| F | 64 | 64 | 4 | 2 | 45 KiB |
| G | 128 | 32 | 8 | 2 | 36 KiB |
| H | 64 | 32 | 4 | 1 | 18 KiB |

完成216组性能测试及648条原始轮次测试。

S = 4096，Warm Graph，单位：μs。

| 配置 | 耗时 |
|---|---:|
| A | 457.376 |
| B | 952.480 |
| C | 558.240 |
| D | 552.608 |
| E | 523.936 |
| F | 519.840 |
| G | 504.880 |
| H | 493.728 |

实验结论：

- Q_TILE = 64 在长序列下具有较好的并行度和 KV 复用平衡。
- KV_TILE = 32 在主循环次数和资源占用之间表现最佳。
- 双缓冲相比单缓冲具有更好的长序列性能。
- 短序列与长序列的最优参数存在差异。
- 更高的 Occupancy 不一定带来更好的实际性能。

## 7. Shape Dispatch

Final 根据输入形状自动选择模板化 Kernel。

| 序列长度 | 配置 | Q_TILE | KV_TILE | Warps |
|---|---|---:|---:|---:|
| 1～16、32 | E | 64 | 16 | 4 |
| 33～64 | D | 32 | 16 | 2 |
| 384、512 | C | 32 | 32 | 2 |
| 其他 | A | 64 | 32 | 4 |

全部采用 KV 双缓冲。

分发规则适用于 B=1、HQ=14、HKV=2、D=64
的 Causal Attention。

其他合法输入形状及 Non-Causal Attention
统一回退至配置 A。

Final 在 CPU 端完成参数选择，
复用 Tune 中的模板化 CUDA Kernel，
不增加额外的 Kernel Launch。

最终分发规则经过23种序列长度的回归测试，
其中15种形状修改了原分发配置：

- 14种形状性能提升。
- 1种形状性能下降。
- 最大耗时降幅11.70%。
- S=510 耗时增加3.48%。

保留相对简洁的分发策略，不针对单个异常形状
继续增加特殊分支。

## 8. Nsight Compute 性能分析

### 8.1 长序列资源占用

S = 4096。

| 指标 | V7 | V8 | V9 | Final |
|---|---:|---:|---:|---:|
| Kernel Duration（μs） | 1128.928 | 691.712 | 564.992 | 548.128 |
| Registers Per Thread | 101 | 86 | 88 | 88 |
| Static Shared Memory（KiB） | 42 | 27 | 27 | 27 |
| Theoretical Occupancy | 16.67% | 25.00% | 25.00% | 25.00% |
| Achieved Occupancy | 15.96% | 22.91% | 22.87% | 22.83% |
| Issue Active | 35.05% | 39.86% | 29.46% | 29.48% |
| Tensor Pipe Activity | 16.56% | 27.00% | 32.95% | 34.01% |
| Instructions Executed | 221570048 | 149836288 | 91012096 | 91012096 |
| Local Load Sectors | 0 | 0 | 0 | 0 |
| Local Store Sectors | 0 | 0 | 0 | 0 |

指标说明：

- Registers Per Thread：每线程寄存器数量。
- Static Shared Memory：静态共享内存。
- Theoretical Occupancy：理论占用率。
- Achieved Occupancy：实际占用率。
- Issue Active：指令发射活跃度。
- Tensor Pipe Activity：张量计算流水线活跃度。
- Instructions Executed：执行的 Warp 指令总数。
- Local Load/Store Sectors：局部内存读写扇区。

### 8.2 Final 不同配置的资源占用

| 指标 | A | C | D | E |
|---|---:|---:|---:|---:|
| Block Threads | 128 | 64 | 64 | 128 |
| Registers Per Thread | 88 | 88 | 80 | 72 |
| Static Shared Memory（KiB） | 27 | 22.5 | 13.5 | 18 |
| Theoretical Occupancy | 25.00% | 16.67% | 25.00% | 41.67% |

各配置均未观察到局部内存读写。

### 8.3 性能分析结论

V8 通过寄存器级融合减少中间共享内存访问，
使每 SM 最大驻留 Block 数由2提高至3。

V9 在资源占用基本不变的情况下，
将执行指令总数降低39.26%，
有效减少非矩阵乘法计算开销。

相比 V7，Final：

- 静态共享内存减少35.71%。
- 理论占用率由16.67%提高至25.00%。
- 执行指令总数减少58.92%。
- Tensor Pipe Activity 由16.56%提高至34.01%。

剩余主要性能限制：

- Math Pipe Throttle（数学流水线限流）。
- Wait（执行依赖等待）。
- Short Scoreboard（短记分牌停顿）。
- 共享内存资源限制。
- 短序列 Grid 并行度不足。

NCU Profiling 与 Benchmark 的缓存、时钟及采样
条件不同，核函数耗时分别记录，不直接混用。

## 9. 正确性验证

全部正式优化版本均完成正确性检查。

Tune 阶段：

- 8组模板配置。
- 1328项正确性测试。
- 48批 Compute Sanitizer 检查。

Final 阶段：

| 测试项目 | 数量 | 结果 |
|---|---:|---|
| 常规正确性 | 62 | PASS |
| Tile 边界 | 26 | PASS |
| 非对齐地址 | 48 | PASS |
| 数值稳定性 | 18 | PASS |
| 形状分发 | 30 | PASS |
| 回退路径 | 14 | PASS |
| 合计 | 198 | PASS |

Compute Sanitizer：

- Memcheck：PASS。
- Racecheck：PASS。
- Synccheck：PASS。

最终分发规则修正后完成全部回归正确性检查、
9批 Compute Sanitizer 检查及92组性能测试。

Final Full Benchmark 最大绝对误差为0.00101447。

## 10. 最终结论

完成从 cuBLAS 非融合基线到 Tensor Core
寄存器级融合 Attention 的逐版本优化。

S = 4096 时，Final 相比 cuBLAS 基线
获得7.56倍加速，相比初始融合版本获得95.05倍加速。

完成 Kernel 模板化、参数搜索和自动形状分发，
在部分序列长度下达到或超过成熟算子接口性能。

保留全部正式实验版本及测试代码，
最终通过 prefill_attention_final 接口
集成至 MiniLLM-CUDA 模型推理流程。

**TASK010：Completed**