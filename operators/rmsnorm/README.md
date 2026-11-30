# CUDA RMSNorm Optimization

## 1. 项目介绍

面向 LLM 推理场景的 RMSNorm CUDA 算子优化，支持 FP16 / FP32，
保持 Qwen2.5 RMSNorm 计算语义，最终集成至 MiniLLM-CUDA。

## 2. 实验环境

- GPU：NVIDIA RTX 5070 Ti（Blackwell，SM 12.0）
- CUDA：13.0
- PyTorch：2.9.1+cu130
- FlashInfer：0.7.6
- Nsight Compute：2025.2.0

## 3. 优化路线

| 版本 | 优化方法 | 状态 |
|---|---|---|
| V0 | Shared Memory Reduction | 已完成 |
| V1 | Synchronization Optimization | 已完成 |
| V2 | Warp Shuffle Reduction | 已完成 |
| V3 | Vectorized Memory Access | 已完成 |
| V3-B | 128-bit Vectorized Memory Access | 已完成 |
| V4 | Mixed Precision | 待开发 |
| V5 | Parameter Tuning | 待开发 |

## 4. Benchmark 性能

FP16，N = 896，Warmup = 20，Repeat = 100。

CUDA Event 中位数耗时，单位：us。

| M | PyTorch | FlashInfer | V0 | V1 | V2 | V3 | V3-B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 31.568 | 12.240 | 6.976 | 6.944 | 6.912 | 6.592 | 6.368 |
| 37 | 30.992 | 11.520 | 6.432 | 6.464 | 6.528 | 6.592 | 6.336 |
| 128 | 31.104 | 11.520 | 6.464 | 6.400 | 6.496 | 6.560 | 6.464 |
| 512 | 31.280 | 11.728 | 6.496 | 6.528 | 6.560 | 6.624 | 6.560 |
| 2048 | 48.208 | 12.816 | 11.936 | 11.840 | 9.872 | 9.824 | 7.840 |
| 4096 | 84.784 | 15.776 | 20.032 | 17.952 | 16.096 | 14.592 | 11.936 |

M = 4096 时，V3-B 相比 PyTorch 加速 7.103x，
相比 V0 加速 1.678x。

## 5. NCU Kernel 性能

FP16，N = 896，时间单位：us。

| 版本 | Decode (M=1) | Prefill (M=4096) | Decode FI Ratio | Prefill FI Ratio |
|---|---:|---:|---:|---:|
| FlashInfer | 2.720 | 12.672 | 100% | 100% |
| V0 | 4.736 | 26.624 | 57.43% | 47.60% |
| V1 | 4.608 | 25.120 | 59.03% | 50.45% |
| V2 | 4.544 | 23.904 | 59.86% | 53.01% |
| V3 | 3.872 | 18.880 | 70.25% | 67.12% |
| V3-B | 2.944 | 14.688 | 92.39% | 86.27% |

FI Ratio = FlashInfer Duration / Current Duration * 100%

Benchmark 与 NCU 计时范围不同。
部分 NCU 数据来自不同的同型号 GPU 实例。
FlashInfer 的 FP16 中间舍入顺序与自研实现存在差异。

## 6. NCU 核心指标

FP16，M = 4096，N = 896。

| 指标 | V0 | V1 | V2 | V3 | V3-B | FlashInfer |
|---|---:|---:|---:|---:|---:|---:|
| Instructions Executed | 6545408 | 5705728 | 5623808 | 5177344 | 3543040 | 1191936 |
| Global Load Requests | 344064 | 344064 | 344064 | 172032 | 49152 | 32768 |
| Global Store Requests | 114688 | 114688 | 114688 | 57344 | 16384 | 16384 |
| Shared Load/Store Instructions | 221184 | 221184 | 73728 | 73728 | 57344 | 32768 |
| Registers Per Thread | 29 | 29 | 29 | 28 | 32 | 44 |
| Achieved Occupancy (%) | 89.43 | 89.79 | 88.36 | 88.80 | 79.06 | 72.56 |
| DRAM Throughput (%) | 31.33 | 33.19 | 34.95 | 44.26 | 56.85 | 66.08 |
| Long Scoreboard | 9.79 | 11.72 | 11.74 | 10.43 | 5.07 | 13.62 |
| Barrier | 6.74 | 8.47 | 7.78 | 5.12 | 10.73 | 2.29 |

Stall 指标为每条发射指令对应的 Warp 停顿周期数。

## 7. 版本分析

### V0

共享内存树形归约，建立标量访存基线。
主要瓶颈为共享内存访问、同步及全局访存开销。

### V1

Block 级同步次数由 10 次减少至 5 次，
共享内存 Wavefronts 减少约 48%。

### V2

采用两级 Warp Shuffle 归约。
共享内存占用由 1024 B 降至 32 B，
Block 级同步次数减少至 2 次，
共享内存访存指令减少 66.67%。

### V3

FP16 使用 half2，FP32 使用 float4。
FP16 全局访存请求减少 50%，
Prefill Kernel 耗时降低 21.02%。

### V3-B

FP16 使用 uint4 实现 128-bit 向量化访存，
FP32 复用 V3，不满足向量化条件时逐级回退。

相比 V3：

- 全局访存请求减少 71.43%。
- 执行指令数量减少 31.57%。
- Decode Kernel 耗时降低 23.97%。
- Prefill Kernel 耗时降低 22.20%。
- 显存吞吐率提升至 56.85%。

当前瓶颈：N = 896 时仅有 112 个线程负责数据计算，
其余 144 个线程仍参与归约和同步。
线程工作量不均衡可能导致 Barrier 停顿增加。

后续重点研究 Block Size 调优及寄存器数据复用。

## 8. 正确性验证

V0、V1、V2、V3、V3-B 均通过 61/61 项统一测试。

覆盖 FP16 / FP32、不同矩阵规模、非对齐地址、
非整除维度、非默认 CUDA Stream 及非法输入。

V3-B 专项 Compute Sanitizer 完整汇总待确认。

## 9. 运行方法

```bash
cd /workspace/CUDA/minillm-cuda
source .venv/bin/activate

python -m minillm.extension
python -m tests.test_rmsnorm --version v3b
python -m benchmarks.benchmark_rmsnorm
```

NCU 报告及 CSV 按版本存放于本地 ncu/ 目录，不上传 GitHub。