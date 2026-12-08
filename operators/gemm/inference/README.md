# TASK009 — GEMM 模型适配与参数调优

## 1. 实验目标

基于 TASK5 HGEMM V10，实现适用于
Qwen2.5-0.5B-Instruct 的 FP16 GEMM 算子。

输入 X[M,K]、权重 W[N,K]，采用 FP32 累加，
计算 Y = XW^T，最终输出 FP16。

## 2. 实验环境

- GPU：NVIDIA RTX 5070 Ti（SM120）
- SM 数量：70
- L2 Cache：48 MiB
- CUDA：13.0
- PyTorch：2.9.1+cu130
- Nsight Compute：2025.2.0

## 3. 实现版本

| 版本 | 核心内容 |
|---|---|
| V0 | HGEMM V10 模型适配、权重布局转换、边界处理 |
| Final | 模板化参数调优、Split-K、自动形状分派 |

Final 保留以下核心优化技术：

- Tensor Core mma.sync
- ldmatrix 寄存器加载
- Shared Memory XOR Swizzle
- 128-bit 向量化异步加载
- Shared Memory 双缓冲
- W 寄存器双缓冲
- FP16 向量化写回
- Split-K 并行计算与 FP32 归约

## 4. 参数调优

- 初始模板配置：36 种
- 正式测试形状：35 组
- 第一轮性能记录：2730 条
- 候选配置复测：2136 条
- Split-K 专项复测：1224 条
- 最终分派配置：7 种基础分块配置
- Split-K 分派：12/35 组

根据冷热缓存相对耗时选择统一配置，
避免推理过程中动态搜索参数。

未测试形状采用邻近形状或通用配置回退。

## 5. Benchmark

测试模式：

- Warm Event：CUDA Event，不清理缓存。
- Warm Graph：CUDA Graph，不清理缓存。
- Cold Event：每次计时前访问 192 MiB 独立缓冲区驱逐 L2。

缓存驱逐耗时不计入算子执行时间。
各实现采用相同测试条件，重复三轮并取中位数。

### 综合性能

| 指标 | Warm Event | Warm Graph | Cold Event |
|---|---:|---:|---:|
| 相比 V0 加速中位数 | 3.77x | 4.44x | 2.04x |
| 相比 V0 最高加速 | 18.95x | 26.55x | 8.90x |
| 超过 V0 | 35/35 | 35/35 | 35/35 |
| 超过 cuBLAS | 7/35 | 10/35 | 6/35 |
| 相对 cuBLAS 性能中位数 | 92.19% | 91.03% | 86.67% |

最高计算吞吐率：82.485 TFLOPS。

对应形状：128 x 151936 x 896，
Config 35，Warm Graph。

### 典型模型形状

M=37，Warm Graph，单位 us。

| 线性层 | V0 | Final | cuBLAS | 加速比 |
|---|---:|---:|---:|---:|
| K/V | 32.362 | 3.050 | 3.434 | 10.61x |
| Q/O | 32.490 | 4.842 | 4.458 | 6.71x |
| Gate/Up | 32.746 | 12.650 | 12.650 | 2.59x |
| Down | 169.578 | 13.930 | 9.578 | 12.17x |
| LM Head | 444.074 | 343.594 | 337.642 | 1.29x |

## 6. Nsight Compute 分析

统一采用 --cache-control all。

### Kernel 执行耗时

单位 us。

| M x N x K | V0 | 参数调优 | Final |
|---|---:|---:|---:|
| 37 x 128 x 896 | 39.94 | 9.38 | 5.50 |
| 37 x 896 x 4864 | 206.37 | 42.43 | 20.16 |
| 1024 x 4864 x 896 | 150.02 | - | 133.82 |
| 128 x 151936 x 896 | - | - | 490.66 |

Split-K 耗时包含 GEMM 与 Reduction Kernel，
不包含 Kernel 之间的启动间隔。

### Down Projection 瓶颈改善

| 指标 | V0 | 参数调优 | Final |
|---|---:|---:|---:|
| Grid Size（Block 数量） | 7 | 84 | 224 |
| Compute Throughput（计算吞吐率） | 3.29% | 16.20% | 35.20% |
| DRAM Throughput（显存吞吐率） | 5.00% | 24.32% | 61.67% |
| Achieved Occupancy（实际占用率） | 16.66% | 4.99% | 25.33% |

缩小分块并引入 Split-K，
提高任务并行度并缩短单 Block 的计算路径。

LM Head 场景的显存吞吐率达到 70.96%，
每线程使用 167 个寄存器，实际占用率为 16.35%。

## 7. 正确性验证

| 测试项目 | 结果 |
|---|---|
| 36 种模板配置 | 288/288 PASS |
| Split-K 正确性 | 345/345 PASS |
| Split-K Memcheck | PASS |
| Split-K Racecheck | PASS |
| Split-K Synccheck | PASS |
| Final 自动分派 | 58/58 PASS |

覆盖非整除边界、非对齐地址、空矩阵、
精确元素映射、非默认 CUDA Stream 及非法输入。

## 8. 实验结论

通过复用 TASK5 HGEMM 优化技术，
结合模型形状进行模板化调优与 Split-K 并行计算，
显著改善了小矩阵及长 K 场景的计算效率。

单 Token Decode 后续优先采用 GEMV Final，
多 Token Prefill 使用 GEMM Final。

当前结果为独立算子性能，
端到端推理收益将在综合集成阶段验证。
