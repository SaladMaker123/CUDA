# MiniLLM-CUDA

面向 Qwen2.5 大语言模型推理的 CUDA C++ 算子开发与性能优化项目。

基于 NVIDIA Blackwell GPU，自主实现高性能 CUDA 算子，
围绕显存访问效率、线程级并行、Tensor Core、
异步流水线及自适应 Kernel 分派进行优化，
逐步完成从独立算子开发到真实模型推理集成的完整工程实践。

## 1. 实验环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti |
| 架构 | Blackwell（SM120） |
| SM 数量 | 70 |
| 显存容量 | 16 GB |
| L2 Cache | 48 MiB |
| 理论显存带宽 | 896 GB/s |
| CUDA Toolkit | 13.0 |
| Nsight Compute | 2025.2.0 |
| PyTorch | 2.9.1+cu130 |
| Transformers | 4.57.6 |
| FlashInfer | 0.7.6 |
| 编程语言 | CUDA C++、C++17、Python |

## 2. 模型配置

| 参数 | 配置 |
|---|---|
| 模型 | Qwen2.5-0.5B-Instruct |
| 参数量 | 494M |
| Transformer 层数 | 24 |
| Hidden Size | 896 |
| Intermediate Size | 4864 |
| Attention Heads | 14 |
| KV Heads | 2 |
| Head Dimension | 64 |
| Vocabulary Size | 151936 |
| 推理精度 | FP16 |

## 3. 开发进度

| 任务 | 开发内容 | 状态 |
|---|---|---|
| TASK001 | 开发环境部署 | 完成 |
| TASK002 | 原始模型推理基线 | 完成 |
| TASK003 | PyTorch CUDA 扩展 | 完成 |
| [TASK004](operators/rmsnorm/) | RMSNorm | 完成 |
| [TASK005](operators/swiglu/) | SwiGLU | 完成 |
| [TASK006](operators/rope/) | RoPE | 完成 |
| [TASK007](operators/softmax/) | Softmax | 完成 |
| [TASK008](operators/gemv/) | GEMV | 完成 |
| [TASK009](operators/gemm/inference/) | GEMM 模型适配 | 完成 |
| [TASK010](operators/prefill_attention/) | Prefill Attention | 进行中（V0 完成） |
| TASK011 | Decode Attention | 待开发 |
| TASK012 | 综合集成与性能分析 | 待开发 |
| TASK013 | 工程完善与项目总结 | 待开发 |

## 4. 核心算子性能

测试平台：NVIDIA RTX 5070 Ti。

| 算子 | 主要性能成果 |
|---|---|
| RMSNorm | 相比 PyTorch 最高加速 8.536× |
| SwiGLU | 相比 PyTorch 最高加速 3.223×，相比 FlashInfer 最高加速 1.352× |
| RoPE | 相比 PyTorch 最高加速 13.570×，相比 FlashInfer 最高加速 1.624× |
| Softmax | 相比 PyTorch 最高加速 1.276×，实测显存带宽 762.41 GB/s |
| GEMV | 相比 cuBLAS 最高加速 1.941×，有效带宽达到 851.00 GB/s |
| GEMM | 相比 V0 最高加速 26.55×，最高吞吐率 82.49 TFLOPS |

各项数据采用对应算子报告中的正式实验结果，
测试形状、计时方式及缓存条件详见各算子实验报告。

以上为独立算子性能，不代表端到端模型推理加速比。

### GEMV 性能

面向单 Token Decode 场景，
通过 Warp 级归约、向量化访存及自适应参数分派优化计算。

- 相比初始版本最高加速 190.38 倍。
- 10 组标准测试中，9 组快于 cuBLAS。
- LM Head 有效带宽达到 851.00 GB/s。
- NCU 实测 DRAM 吞吐率达到 768.15 GB/s。

### GEMM 性能

面向多 Token Prefill 场景，
采用 Tensor Core、模板化分块、Split-K 及自动形状分派。

完成 36 种模板配置、35 组模型矩阵形状的参数搜索，
并针对小矩阵及长 K 场景进行专项优化。

| 指标 | Warm Event | Warm Graph | Cold Event |
|---|---:|---:|---:|
| 相比 V0 加速中位数 | 3.77× | 4.44× | 2.04× |
| 相比 V0 最高加速 | 18.95× | 26.55× | 8.90× |
| 相对 cuBLAS 性能中位数 | 92.19% | 91.03% | 86.67% |

35 组矩阵形状在三种测试模式下均优于 V0。

## 5. 核心优化技术

| 优化方向 | 技术实现 |
|---|---|
| 并行归约 | Shared Memory Reduction、Warp Shuffle |
| 访存优化 | 合并访存、128-bit 向量化加载、half2 |
| 数据复用 | Shared Memory Cache、Register Blocking |
| Tensor Core | mma.sync、ldmatrix |
| 异步流水线 | cp.async、共享内存双缓冲 |
| 共享内存布局 | XOR Swizzle |
| K 方向并行 | Split-K、FP32 部分结果归约 |
| 参数调优 | Block Size、Warp Tile、Vector Width、Split-K |
| 自适应分派 | 根据输入形状选择 Kernel 与模板参数 |
| 性能分析 | Nsight Compute、CUDA Event、CUDA Graph |
| 工程集成 | PyTorch C++ Extension、CUDA Stream |

## 6. 原始模型推理基线

测试模型：Qwen2.5-0.5B-Instruct。

FP16，Batch Size=1，输入 37 Token，
固定生成 128 Token。

| 性能指标 | 基线结果 |
|---|---:|
| TTFT（首词元延迟） | 24.751 ms |
| TPOT（每输出词元耗时） | 22.311 ms/token |
| 总生成延迟 | 2.859 s |
| 整体吞吐量 | 44.785 tokens/s |
| 解码吞吐量 | 44.829 tokens/s |
| 峰值显存分配量 | 0.943 GiB |

当前已完成主要基础推理算子的独立开发与性能验证。
Attention 算子开发完成后，将进行完整模型集成，
并评估 Prefill、Decode 及端到端推理性能。
