# TASK010 — Prefill Attention

面向 Qwen2.5-0.5B-Instruct 的 FP16 GQA Prefill Attention，
逐步实现算子融合、Online Softmax、数据复用、
Tensor Core 及异步流水线优化。

## 1. 实验环境

| 项目 | 配置 |
|---|---|
| GPU | RTX 5070 Ti |
| 架构 | Blackwell（SM120） |
| SM 数量 | 70 |
| L2 Cache | 48 MiB |
| CUDA | 13.0 |
| Nsight Compute | 2025.2.0 |
| PyTorch | 2.9.1+cu130 |
| FlashInfer | 0.7.6 |
| 数据精度 | FP16 |
| 数据布局 | BHSD |

## 2. 版本规划

| 版本 | 核心技术 | 状态 |
|---|---|---|
| V0 | cuBLAS Batched GEMM + Softmax Final | 完成 |
| V1 | Online Softmax、Kernel Fusion | 待开发 |
| V2 | Warp Shuffle 并行归约 | 待开发 |
| V3 | Shared Memory Tiling、KV 数据复用 | 待开发 |
| V4 | Register Tiling、向量化访存 | 待开发 |
| V5 | Tensor Core | 待开发 |
| V6 | Async Pipeline、异步双缓冲 | 待开发 |
| Final | 参数调优与自适应分派 | 待开发 |

## 3. V0 — 非融合基线

采用 cuBLAS Strided Batched GEMM 与自研 Softmax Final，
构建完整的非融合 Attention 基线。

计算流程：

1. Batched GEMM：QK^T + Scaling。
2. Causal Mask：独立掩码 Kernel。
3. Softmax Final：计算归一化概率。
4. Batched GEMM：PV。

通过 GQA Group 合并矩阵行维度，
一次 Batched GEMM 处理全部 KV Head，
避免 CPU 分组循环及额外 Kernel 启动。

Q、K、V、A、P、O 均采用 FP16 存储，
GEMM 与 Softmax 内部采用 FP32 计算。

正确性验证：

- 算子正确性测试：43/43 PASS。
- Benchmark 正确性比较：27/27 PASS。
- Compute Sanitizer Memcheck：PASS。
- FP32 Reference 最大绝对误差：0.001889。

## 4. Benchmark

固定测试参数：

- Batch Size：1。
- Query Heads：14。
- KV Heads：2。
- Head Dimension：64。
- GQA Group Size：7。
- Causal Mask：True。

对照实现：

- PyTorch SDPA：强制 FlashAttention 后端。
- FlashInfer：强制 FA2 后端。

统一连续 BHSD 输入输出，必要的布局转换计入耗时。
每种配置重复 3 轮并取中位数。

三种计时模式：

- Warm Event：不主动驱逐 L2。
- Warm Graph：CUDA Graph，不主动驱逐 L2。
- Cold Event：每次计时前访问 192 MiB 缓冲区。

CUDA Graph Ops 根据序列长度设置为 16、8、4 或 1，
同一形状下各实现保持一致。

全部 81 组性能测试通过。

### Warm Event

单位：us。

| S | V0 | PyTorch | FlashInfer |
|---:|---:|---:|---:|
| 16 | 16.704 | 11.936 | 27.632 |
| 37 | 16.640 | 11.936 | 28.192 |
| 64 | 16.624 | 11.936 | 27.616 |
| 128 | 16.064 | 11.936 | 28.928 |
| 256 | 25.536 | 11.776 | 28.352 |
| 512 | 61.088 | 18.080 | 31.952 |
| 1024 | 216.736 | 54.976 | 64.864 |
| 2048 | 915.776 | 142.352 | 156.672 |
| 4096 | 3472.736 | 426.800 | 450.240 |

### Warm Graph

单位：us。

| S | V0 | PyTorch | FlashInfer |
|---:|---:|---:|---:|
| 16 | 4.714 | 5.354 | 6.762 |
| 37 | 5.738 | 5.482 | 6.890 |
| 64 | 5.437 | 5.610 | 7.020 |
| 128 | 8.428 | 5.610 | 8.812 |
| 256 | 18.028 | 8.812 | 12.524 |
| 512 | 55.274 | 15.722 | 22.954 |
| 1024 | 210.006 | 53.844 | 59.990 |
| 2048 | 908.720 | 139.432 | 150.960 |
| 4096 | 3470.496 | 427.808 | 450.240 |

### Cold Event

单位：us。

| S | V0 | PyTorch | FlashInfer |
|---:|---:|---:|---:|
| 16 | 12.448 | 8.192 | 16.384 |
| 37 | 14.016 | 8.192 | 16.384 |
| 64 | 14.016 | 8.192 | 16.384 |
| 128 | 18.432 | 8.512 | 18.432 |
| 256 | 30.720 | 12.288 | 20.480 |
| 512 | 67.904 | 20.480 | 34.816 |
| 1024 | 219.648 | 57.664 | 73.696 |
| 2048 | 923.120 | 142.432 | 165.888 |
| 4096 | 3488.256 | 427.104 | 466.592 |

短序列主要受到算子提交与固定开销影响。
长序列下，中间矩阵访存和稠密计算成本迅速增加。

S=4096 时，Warm Graph 模式下 PyTorch 与 FlashInfer
分别达到 V0 的约 8.11 倍和 7.71 倍性能。

## 5. Nsight Compute 分析

采用 Kernel Replay、cache-control all、
clock-control base，采集完整性能指标。

四种代表性形状均实际启动 4 个 Kernel。

### Kernel Duration（核函数执行耗时）

单位：us。

| S | QK^T | Mask | Softmax | PV |
|---:|---:|---:|---:|---:|
| 128 | 3.840 | 3.872 | 2.944 | 3.968 |
| 512 | 15.872 | 35.520 | 12.608 | 15.648 |
| 1024 | 54.240 | 135.520 | 42.048 | 47.136 |
| 4096 | 940.864 | 992.992 | 1200.064 | 643.968 |

### 关键性能指标

| 指标 | S=512 | S=1024 | S=4096 |
|---|---:|---:|---:|
| Mask 计算吞吐率 | 72.38% | 75.14% | 78.82% |
| Mask 显存吞吐率 | 0.04% | 0.65% | 25.01% |
| Softmax 显存吞吐率 | 66.33% | 84.95% | 86.59% |
| Softmax 显存带宽（GB/s） | 582.72 | 748.71 | 764.14 |
| PV 显存带宽（GB/s） | 478.13 | 629.87 | 745.18 |
| PV 实际占用率 | 47.03% | 8.39% | 16.36% |

### 瓶颈结论

- 独立 Mask 存在较大的索引及指令执行开销，
  S=1024 时占四个 Kernel 耗时之和的 48.58%。
- Softmax 在长序列下主要受显存带宽限制，
  实测带宽达到 764.14 GB/s。
- PV GEMM 受到窄输出维度、资源占用及显存带宽限制。
- A、P 中间矩阵空间随序列长度平方增长。
  S=4096 时理论合计容量达到 896 MiB。
- S=4096 时四个 Kernel 独立采集的 DRAM 流量
  合计约 2.08 GB。
- 稠密 GEMM 无法跳过因果掩码对应的无效计算区域。

NCU 数据来自逐 Kernel 冷缓存重放，
不能直接等同于完整 Attention 的实际执行耗时和流量。

后续通过 Online Softmax 和 Kernel Fusion 消除完整
A、P 中间矩阵及独立 Mask、Softmax Kernel。
