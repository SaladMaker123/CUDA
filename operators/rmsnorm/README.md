# CUDA RMSNorm Optimization

## 1. 项目介绍

面向 LLM 推理场景的 RMSNorm CUDA 算子优化，支持 FP16 / FP32，
保持 Qwen2.5 RMSNorm 计算语义，提供自动参数分派接口，
后续集成至 MiniLLM-CUDA。

## 2. 实验环境

- GPU：NVIDIA RTX 5070 Ti（Blackwell，SM 12.0）
- CUDA：13.0
- PyTorch：2.9.1+cu130
- FlashInfer：0.7.6
- Nsight Compute：2025.2.0

## 3. 优化路线

| 版本 | 优化方法 | 状态 |
|---|---|---|
| V0 | Shared Memory Reduction | 完成 |
| V1 | Synchronization Optimization | 完成 |
| V2 | Warp Shuffle Reduction | 完成 |
| V3 | Vectorized Memory Access | 完成 |
| V3-B | 128-bit Vectorized Memory Access | 完成 |
| V4 | Mixed Precision | 数值验证失败 |
| V5 | Block Size Tuning | 完成 |
| Final | Automatic Dispatch | 完成 |

## 4. Benchmark 性能

FP16，N = 896，Warmup = 20，Repeat = 100。
CUDA Event 中位数耗时，单位：us。

| M | PyTorch | FlashInfer | V0 | V3-B | V5-64 | V5-128 | V5-256 | V5-512 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 31.648 | 11.856 | 6.864 | 6.368 | 6.656 | 6.464 | 6.416 | 6.368 |
| 37 | 30.640 | 11.712 | 6.464 | 6.336 | 6.592 | 6.368 | 6.400 | 6.400 |
| 128 | 30.800 | 11.600 | 6.432 | 6.464 | 6.528 | 6.528 | 6.496 | 6.496 |
| 512 | 31.024 | 11.776 | 6.576 | 6.560 | 6.592 | 6.752 | 6.624 | 6.592 |
| 2048 | 47.792 | 12.816 | 11.904 | 7.872 | 8.672 | 6.608 | 8.432 | 11.808 |
| 4096 | 84.400 | 15.808 | 20.112 | 11.904 | 9.888 | 10.464 | 12.656 | 18.080 |

M = 4096 时，V5-64 相比 PyTorch 加速 8.536x，
相比 V0 加速 2.034x。

## 5. NCU Kernel 性能

FP16，N = 896，时间单位：us。

| 版本 | Decode (M=1) | Prefill (M=4096) |
|---|---:|---:|
| V0 | 4.736 | 26.624 |
| V1 | 4.608 | 25.120 |
| V2 | 4.544 | 23.904 |
| V3 | 3.872 | 18.880 |
| V3-B | 2.944 | 14.688 |
| V4 | 2.912 | 15.264 |
| V3-B（复测） | 2.880 | 14.528 |
| V5-64 | 4.096 | 16.064 |
| V5-128 | 2.944 | 13.088 |
| V5-256 | 2.880 | 14.784 |
| V5-512 | 2.944 | 24.672 |
| FlashInfer | 2.720 | 12.672 |

V5-128 的 Prefill Kernel 耗时相比 V0 降低 50.84%，
达到 FlashInfer 历史实测性能的 96.82%。

V5-256 的 Decode Kernel 性能达到 FlashInfer 历史实测性能的 94.44%。

性能比例 = FlashInfer Duration / Current Duration * 100%

部分 NCU 数据来自不同的同型号 GPU 实例。
Benchmark 与 NCU 的计时范围及缓存状态存在差异。
FlashInfer 的 FP16 中间舍入顺序与自研实现存在差异。

## 6. 版本分析

### V0 — Shared Memory Reduction

采用共享内存树形归约，建立标量访存基线。

### V1 — Synchronization Optimization

Block 级同步次数由 10 次减少至 5 次，
共享内存 Wavefronts 减少约 48%。

### V2 — Warp Shuffle Reduction

采用两级 Warp Shuffle 归约。
共享内存占用由 1024 B 降至 32 B，
Block 级同步次数减少至 2 次。

### V3 — Vectorized Memory Access

FP16 使用 half2，FP32 使用 float4。
FP16 全局访存请求减少 50%，
Prefill Kernel 耗时降低 21.02%。

### V3-B — 128-bit Vectorized Memory Access

FP16 使用 uint4 实现 128-bit 向量化访存。

相比 V3：
- 全局访存请求减少 71.43%。
- 执行指令数量减少 31.57%。
- Decode Kernel 耗时降低 23.97%。
- Prefill Kernel 耗时降低 22.20%。

N = 896 时仅有 112 个线程负责数据计算，
其余 144 个线程仍参与归约和同步。

### V4 — Mixed Precision

尝试使用 FP16 进行平方计算及累加归约。

实验发现 FP16 平方和存在严重溢出风险，
且未获得稳定的性能收益。

该版本未通过统一正确性测试，仅作为实验记录保留，
不参与最终参数分派。

### V5 — Block Size Tuning

基于 V3-B，采用模板参数支持 64、128、256、512 四种线程配置。

FP16 保留 uint4、half2 和标量路径，
FP32 保留 float4 和标量路径。

所有路径均采用 FP32 累加。

## 7. V5 核心指标

FP16，M = 4096，N = 896。
使用同轮采集的 V3-B 作为对照基线。

| 指标 | V3-B | V5-64 | V5-128 | V5-256 | V5-512 |
|---|---:|---:|---:|---:|---:|
| Instructions Executed | 3543040 | 2580480 | 2838528 | 3543040 | 4952064 |
| Global Load Requests | 49152 | 61440 | 49152 | 49152 | 49152 |
| Global Store Requests | 16384 | 20480 | 16384 | 16384 | 16384 |
| Shared Load/Store Instructions | 57344 | 24576 | 40960 | 57344 | 90112 |
| Shared Memory Wavefronts | 284371 | 103154 | 169023 | 284249 | 513135 |
| Registers Per Thread | 32 | 32 | 32 | 32 | 32 |
| Achieved Occupancy (%) | 80.79 | 84.51 | 87.04 | 80.78 | 78.83 |
| Long Scoreboard | 5.221 | 22.136 | 16.176 | 5.133 | 3.093 |
| Barrier | 10.644 | 5.939 | 4.048 | 10.706 | 17.212 |
| DRAM Bandwidth (GB/s) | 506.19 | 457.78 | 561.88 | 497.42 | 298.06 |

Stall 指标为每条发射指令对应的 Warp 停顿周期数。

V5-128 相比 V3-B：

- 执行指令数量减少 19.88%。
- 共享内存 Wavefronts 减少 40.56%。
- Barrier 停顿指标降低 61.97%。
- 实际占用率提高 6.25 个百分点。
- 实测显存带宽提高 11.00%。
- Prefill Kernel 耗时降低 9.91%。

## 8. 最终参数分派

| 数据类型 | 输入条件 | BLOCK_SIZE |
|---|---|---:|
| FP16 | N = 896，M = 1 | 256 |
| FP16 | N = 896，M > 1 | 128 |
| FP16 | N != 896 | 256 |
| FP32 | All | 256 |
