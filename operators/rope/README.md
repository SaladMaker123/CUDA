# RoPE CUDA Kernel Optimization

## 1. 项目目标

实现并优化 Qwen2.5-0.5B-Instruct 的 RoPE
（旋转位置编码）算子，支持 FP16 / FP32，
提供 MiniLLM-CUDA 统一调用接口。

采用 Split-half（前后半区配对）方式：

    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin

输入布局：

- Q：[T, Hq, D]
- K：[T, Hk, D]
- Cos / Sin：[T, D/2]

目标模型参数：Hq=14，Hk=2，D=64。

保留 FP16 中间舍入，匹配 PyTorch 原生计算语义。

## 2. 实验环境

- GPU：RTX 5070 Ti（Blackwell / SM120）
- SM：70
- L2 Cache：48 MiB
- 理论显存带宽：896 GB/s
- CUDA：13.0
- PyTorch：2.9.1+cu130
- FlashInfer：0.7.6
- Nsight Compute：2025.2.0
- Warmup / Repeat：20 / 100

## 3. 优化路线

| 版本 | 优化方法 | 状态 |
|---|---|---|
| V0 | Scalar Baseline（标量基线） | 完成 |
| V1 | Template Specialization（模板特化） | 待开发 |
| V2 | Head-wise Mapping（按 Head 映射） | 待开发 |
| V3 | 128-bit Vectorization（128位向量化） | 待开发 |
| V4 | Sub-warp Mapping（子 Warp 映射） | 待开发 |
| V5 | Register Reuse（旋转系数寄存器复用） | 待开发 |
| Final | Parameter Tuning & Dispatch（参数调优与自动分派） | 待开发 |

## 4. V0 实现

- Block Size = 256。
- 每线程处理一组配对元素。
- D=64 时，每个 Warp 负责一个 Head。
- Q/K 在同一个 Kernel 中处理。
- 使用运行时参数完成索引计算。
- 标量访存，非原地计算。
- 不使用共享内存及向量化访存。

## 5. 正确性验证

| 测试项目 | 结果 |
|---|---:|
| FP16 正确性测试 | 14/14 |
| FP32 正确性测试 | 14/14 |
| 非法输入测试 | 8/8 |
| FlashInfer 数值对照 | 12/12 |
| Compute Sanitizer | 0 errors |

自研算子与 PyTorch 参考结果精确数值匹配。

FlashInfer 使用 FP32 旋转系数及 FP32 中间计算，
与自研算子的 FP16 中间舍入语义存在差异。

## 6. Benchmark

耗时中位数，单位 μs。

### FP16（D=64）

| T | PyTorch | FlashInfer | V0 |
|---:|---:|---:|---:|
| 1 | 51.344 | 15.184 | 10.096 |
| 37 | 50.560 | 14.688 | 9.728 |
| 128 | 48.880 | 14.384 | 9.664 |
| 512 | 49.504 | 14.400 | 9.680 |
| 2048 | 54.464 | 14.480 | 13.536 |
| 4096 | 85.312 | 18.656 | 18.112 |

### FP32（D=64）

| T | PyTorch | V0 |
|---:|---:|---:|
| 1 | 48.288 | 9.632 |
| 37 | 48.560 | 9.632 |
| 128 | 48.656 | 9.696 |
| 512 | 48.480 | 9.760 |
| 2048 | 58.752 | 13.568 |
| 4096 | 132.208 | 19.616 |

### 扩展维度（D=128）

| T | FP16 PyTorch | FlashInfer | FP16 V0 | FP32 PyTorch | FP32 V0 |
|---:|---:|---:|---:|---:|---:|
| 1 | 48.768 | 14.336 | 9.568 | 50.848 | 9.600 |
| 37 | 49.200 | 14.480 | 9.760 | 49.168 | 9.584 |
| 128 | 48.816 | 14.304 | 9.632 | 48.544 | 9.696 |
| 512 | 48.416 | 14.432 | 9.568 | 48.576 | 9.664 |
| 2048 | 85.312 | 18.432 | 18.112 | 132.480 | 18.112 |
| 4096 | 183.680 | 18.592 | 34.496 | 353.664 | 75.024 |

- 24组测试均快于 PyTorch，最大加速比 7.314x。
- 12组 FP16 测试中11组快于 FlashInfer，
  最大加速比 1.510x。
- 大规模 D=128 输入仍落后于 FlashInfer。

Benchmark 使用预计算旋转系数，排除输入布局转换。
结果为 CUDA Event 测量的算子调用延迟，
不等同于纯 Kernel 耗时。

## 7. Nsight Compute

采用 --cache-control all 进行性能采集。

### Kernel 耗时（μs）

| T | D | V0 FP16 | FlashInfer FP16 | V0 FP32 |
|---:|---:|---:|---:|---:|
| 1 | 64 | 2.464 | 2.688 | — |
| 4096 | 64 | 24.224 | 15.200 | 26.688 |
| 4096 | 128 | 46.816 | 28.256 | 57.888 |

### FP16 性能指标（T=4096，D=64）

| 指标 | V0 | FlashInfer |
|---|---:|---:|
| Instructions Executed | 9764864 | 2213888 |
| Global Load Requests | 262144 | 114688 |
| Global Store Requests | 131072 | 16384 |
| Registers Per Thread | 24 | 40 |
| Achieved Occupancy | 83.46% | 84.30% |
| SM Throughput | 64.25% | 23.18% |
| DRAM Throughput | 41.90% | 70.96% |
| DRAM Bandwidth (GB/s) | 368.86 | 623.39 |
| L2 Hit Rate | 5.94% | 52.16% |

## 8. 瓶颈分析

- V0 大规模 FP16 执行指令数为 FlashInfer 的4.41倍。
  运行时整数除法及取模可能带来较大的索引计算开销。
- 全局访存请求数量为 FlashInfer 的3倍，
  但标量访存已具备良好的合并访存特性。
- 单 Token 仅启动2个 Block，任务并行度有限。
- FP32 大规模输入的 DRAM 吞吐率最高达到85.99%，
  显存带宽限制更加明显。
- 不同 Head 重复读取 Cos/Sin，存在数据复用空间。

V1 保持线程映射及访存方式不变，
通过编译期常量优化索引计算。

当前 NCU 为单次采集结果，具体瓶颈贡献
及优化收益需要通过后续控制变量实验验证。

## 9. 运行方法

在 MiniLLM-CUDA 虚拟环境下执行：

    cd /workspace/CUDA/minillm-cuda

正确性测试：

    python -m tests.test_rope --version v0

FlashInfer 数值对照：

    python -m tests.test_rope_flashinfer --version v0

性能测试：

    python -m benchmarks.benchmark_rope --version v0

## 10. 参考项目

- https://github.com/BhargavKumarNath/custom_cuda_kernels
- https://github.com/flashinfer-ai/flashinfer/tree/v0.7.6

保留全部实验版本，根据正确性及实测性能
选择最终执行路径。
