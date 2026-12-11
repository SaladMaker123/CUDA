# MiniLLM-CUDA — 推理工程

基于 PyTorch 和 Transformers 的 Qwen2.5 推理工程，
通过 PyTorch C++ Extension 接入自研 CUDA 算子。

完整项目介绍及算子性能见[项目总 README](../README.md)。

## 1. 开发环境

| 项目 | 配置 |
|---|---|
| GPU | RTX 5070 Ti（SM120） |
| OS | Ubuntu 22.04 |
| CUDA | 13.0.3 |
| Python | 3.10.12 |
| PyTorch | 2.9.1+cu130 |
| Transformers | 4.57.6 |
| FlashInfer | 0.7.6 |
| Nsight Compute | 2025.2.0 |

## 2. CUDA 扩展

统一调用链路：

Python → C++ Binding → CUDA Launcher → CUDA Kernel

已完成算子：

- Vector Add
- RMSNorm
- SwiGLU
- RoPE
- Softmax
- GEMV
- GEMM

支持自定义 CUDA Stream、张量合法性检查、
多版本性能对照、模板参数调优及自动形状分派。

各算子源码及实验报告保存在上级 operators 目录。

## 3. 模型推理基线

模型：Qwen2.5-0.5B-Instruct。

推理精度：FP16。

Attention Backend：SDPA。

KV Cache：开启。

Batch Size=1，输入 37 Token，
固定输出 128 Token，预热 2 次，测试 5 次。

| 性能指标 | 平均值 | 标准差 |
|---|---:|---:|
| TTFT（首词元延迟） | 24.751 ms | 0.154 ms |
| TPOT（每输出词元耗时） | 22.311 ms/token | 0.344 ms/token |
| 总生成延迟 | 2.859 s | 0.044 s |
| 整体吞吐量 | 44.785 tokens/s | 0.673 tokens/s |
| 解码吞吐量 | 44.829 tokens/s | 0.680 tokens/s |
| 峰值显存分配量 | 0.943 GiB | - |

测试采用 Streamer 记录 Token 生成时刻，
包含框架调度、Kernel 启动及 Token 回传开销，
不包含模型加载及分词时间。

模型权重版本哈希尚未记录。

## 4. 性能验证

- PyTorch、cuBLAS、FlashInfer、OneFlow 性能对照。
- CUDA Event 与 CUDA Graph 性能测试。
- Nsight Compute 硬件指标分析。
- Compute Sanitizer 内存访问与同步检查。
- 非整除边界、非对齐地址及非法输入验证。

GEMM 支持三种 Benchmark 模式：

| 模式 | 缓存策略 |
|---|---|
| Warm Event | 不主动驱逐缓存 |
| Warm Graph | 不主动驱逐缓存 |
| Cold Event | 每次计时前驱逐 L2 Cache |

历史算子的性能数据采用各自实验报告中的测试条件。

端到端模型推理不主动清理算子之间的 L2 Cache。

## 5. 当前开发阶段

TASK001～TASK009 已完成。

TASK010 已完成 V0 非融合基线，正在进行 FlashAttention 优化。

当前处于基础推理算子开发阶段，
尚未完成全部算子的模型内部替换。

后续完成 Prefill Attention、Decode Attention，
再进行完整模型集成与端到端性能验证。
