#include <vector>
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <utility>

torch::Tensor vectorAdd(
    torch::Tensor A,
    torch::Tensor B
);

torch::Tensor rmsnormV0(
    torch::Tensor X,
    torch::Tensor W,
    double eps
);

torch::Tensor rmsnormV1(
    torch::Tensor X,
    torch::Tensor W,
    double eps
);

torch::Tensor rmsnormV2(
    torch::Tensor X,
    torch::Tensor W,
    double eps
);

torch::Tensor rmsnormV3(
    torch::Tensor X,
    torch::Tensor W,
    double eps
);

torch::Tensor rmsnormV3B(
    torch::Tensor X,
    torch::Tensor W,
    double eps
);

torch::Tensor rmsnormV4(
    torch::Tensor X,
    torch::Tensor W,
    double eps
);

torch::Tensor rmsnormV5(
    torch::Tensor X,
    torch::Tensor W,
    double eps,
    int64_t blockSize
);

torch::Tensor swigluV0(
    torch::Tensor G,
    torch::Tensor U
);

torch::Tensor swigluV1(
    torch::Tensor G,
    torch::Tensor U
);

torch::Tensor swigluV2(
    torch::Tensor G,
    torch::Tensor U
);

torch::Tensor swigluV3(
    torch::Tensor G,
    torch::Tensor U
);

torch::Tensor swigluV4(
    torch::Tensor G,
    torch::Tensor U
);

torch::Tensor swigluV5(
    torch::Tensor G,
    torch::Tensor U,
    int64_t blockSize,
    int64_t vectorWidth
);

std::pair<int64_t, int64_t> selectSwiGLUConfig(
    const torch::Tensor& G
);

torch::Tensor swigluFinal(
    torch::Tensor G,
    torch::Tensor U
);

std::pair<torch::Tensor, torch::Tensor> ropeV0(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor Cos,
    torch::Tensor Sin
);

std::pair<torch::Tensor, torch::Tensor> ropeV1(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor Cos,
    torch::Tensor Sin
);

std::pair<torch::Tensor, torch::Tensor> ropeV2(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor Cos,
    torch::Tensor Sin
);

std::pair<torch::Tensor, torch::Tensor> ropeV3(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor Cos,
    torch::Tensor Sin
);

std::pair<torch::Tensor, torch::Tensor> ropeV3B32(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor Cos,
    torch::Tensor Sin
);

std::pair<torch::Tensor, torch::Tensor> ropeV4(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor Cos,
    torch::Tensor Sin
);

std::pair<torch::Tensor, torch::Tensor> ropeV5(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor Cos,
    torch::Tensor Sin
);

std::pair<torch::Tensor, torch::Tensor>
ropeV3WithBlockSize(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor Cos,
    torch::Tensor Sin,
    int blockSize
);

std::pair<torch::Tensor, torch::Tensor> ropeFinal(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor Cos,
    torch::Tensor Sin
);

torch::Tensor softmaxV0(
    torch::Tensor X
);

torch::Tensor softmaxV1(
    torch::Tensor X
);

torch::Tensor softmaxV2(
    torch::Tensor X
);

torch::Tensor softmaxV3(
    torch::Tensor X
);

torch::Tensor softmaxV4(
    torch::Tensor X
);

torch::Tensor softmaxV5(
    torch::Tensor X
);

torch::Tensor softmaxV6(
    torch::Tensor X
);

torch::Tensor softmaxV7(
    torch::Tensor X
);

torch::Tensor softmaxFinal(
    torch::Tensor X
);

torch::Tensor gemvV0(
    torch::Tensor W,
    torch::Tensor X
);

torch::Tensor gemvV1(
    torch::Tensor W,
    torch::Tensor X
);

torch::Tensor gemvV2(
    torch::Tensor W,
    torch::Tensor X
);

torch::Tensor gemvV3(
    torch::Tensor W,
    torch::Tensor X
);

torch::Tensor gemvV4(
    torch::Tensor W,
    torch::Tensor X
);

torch::Tensor gemvV5(
    torch::Tensor W,
    torch::Tensor X
);

torch::Tensor gemvV6(
    torch::Tensor W,
    torch::Tensor X
);

torch::Tensor gemvV7(
    torch::Tensor W,
    torch::Tensor X
);

torch::Tensor gemvV8(
    torch::Tensor W,
    torch::Tensor X
);

torch::Tensor gemvFinal(
    torch::Tensor W,
    torch::Tensor X
);

torch::Tensor gemvTune(
    torch::Tensor W,
    torch::Tensor X,
    int64_t blockSize,
    int64_t vec,
    int64_t rowsPerWarp
);

torch::Tensor gemvV7Split(
    torch::Tensor W,
    torch::Tensor X,
    int64_t splitK
);

torch::Tensor gemvV8Split(
    torch::Tensor W,
    torch::Tensor X,
    int64_t splitK
);

torch::Tensor gemvCublas(
    torch::Tensor W,
    torch::Tensor X
);


torch::Tensor gemmV0(
    torch::Tensor X,
    torch::Tensor W
);


torch::Tensor gemmCublas(
    torch::Tensor X,
    torch::Tensor W
);


torch::Tensor gemmTune(
    torch::Tensor X,
    torch::Tensor W,
    int64_t configId
);

std::vector<std::vector<int64_t>> gemmConfigs();


torch::Tensor gemmSplitTune(
    torch::Tensor X,
    torch::Tensor W,
    int64_t configId,
    int64_t splitK
);


torch::Tensor gemmFinal(
    torch::Tensor X,
    torch::Tensor W
);

std::vector<int64_t> gemmFinalConfig(
    int64_t M,
    int64_t N,
    int64_t K
);

torch::Tensor prefillAttentionV0(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool causal
);

torch::Tensor prefillAttentionV1(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool causal
);

torch::Tensor prefillAttentionV2(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool causal
);

torch::Tensor prefillAttentionV3(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool causal
);

torch::Tensor prefillAttentionV4(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool causal
);

torch::Tensor prefillAttentionV5(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool causal
);

torch::Tensor prefillAttentionV5B(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool causal
);

torch::Tensor prefillAttentionV6(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool causal
);

torch::Tensor prefillAttentionV7(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    bool causal
);


at::Tensor prefillAttentionV8(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    bool causal
);


at::Tensor prefillAttentionV9(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    bool causal
);


at::Tensor prefillAttentionTune(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    bool causal,
    int64_t configId
);


at::Tensor prefillAttentionFinal(
    at::Tensor Q,
    at::Tensor K,
    at::Tensor V,
    bool causal
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("vector_add", &vectorAdd, "CUDA Vector Add");

    m.def("rmsnorm_v0", &rmsnormV0, "CUDA RMSNorm V0");

    m.def("rmsnorm_v1", &rmsnormV1, "CUDA RMSNorm V1");

    m.def("rmsnorm_v2", &rmsnormV2, "CUDA RMSNorm V2");

    m.def("rmsnorm_v3", &rmsnormV3, "CUDA RMSNorm V3");

    m.def("rmsnorm_v3b", &rmsnormV3B, "CUDA RMSNorm V3-B");
    m.def("rmsnorm_v4", &rmsnormV4, "CUDA RMSNorm V4");
    m.def("rmsnorm_v5", &rmsnormV5, "CUDA RMSNorm V5");

    m.def("swiglu_v0", &swigluV0, "CUDA SwiGLU V0");
    m.def("swiglu_v1", &swigluV1, "CUDA SwiGLU V1");
    m.def("swiglu_v2", &swigluV2, "CUDA SwiGLU V2");
    m.def("swiglu_v3", &swigluV3, "CUDA SwiGLU V3");
    m.def("swiglu_v4", &swigluV4, "CUDA SwiGLU V4");
    m.def("swiglu_v5", &swigluV5, "CUDA SwiGLU V5");
    m.def("select_swiglu_config", &selectSwiGLUConfig);
    m.def("swiglu", &swigluFinal, "CUDA SwiGLU Final");
    m.def("rope_v0", &ropeV0, "CUDA RoPE V0");
    m.def("rope_v1", &ropeV1, "CUDA RoPE V1");
    m.def("rope_v2", &ropeV2, "CUDA RoPE V2");
    m.def("rope_v3_b32", &ropeV3B32, "CUDA rope_v3_b32");
    m.def("rope_v3", &ropeV3, "CUDA rope_v3");
    m.def("rope_v3_with_block_size", &ropeV3WithBlockSize, "CUDA RoPE V3 configurable block size");
    m.def("rope_v4", &ropeV4, "CUDA RoPE V4");
    m.def("rope_v5", &ropeV5, "CUDA RoPE V5");
    m.def("rope_final", &ropeFinal, "CUDA RoPE Final");
    m.def("softmax_v0", &softmaxV0, "CUDA Softmax V0");
    m.def("softmax_v1", &softmaxV1, "CUDA Softmax V1");
    m.def("softmax_v2", &softmaxV2, "CUDA Softmax V2");
    m.def("softmax_v3", &softmaxV3, "CUDA Softmax V3");
    m.def("softmax_v4", &softmaxV4, "CUDA Softmax V4");
    m.def("softmax_v5", &softmaxV5, "CUDA Softmax V5");
    m.def("softmax_v6", &softmaxV6, "CUDA Softmax V6");
    m.def("softmax_v7", &softmaxV7, "CUDA Softmax V7");
    m.def("softmax_final", &softmaxFinal, "CUDA Softmax Final");
    m.def("gemv_cublas", &gemvCublas);
    m.def("gemm_v0", &gemmV0);
    m.def("gemm_tune", &gemmTune);
    m.def("gemm_split_tune", &gemmSplitTune);
    m.def("gemm_final", &gemmFinal);
    m.def("prefill_attention_v0", &prefillAttentionV0);
    m.def("prefill_attention_v1", &prefillAttentionV1);
    m.def("prefill_attention_v2", &prefillAttentionV2);
    m.def("prefill_attention_v3", &prefillAttentionV3);
    m.def("prefill_attention_v4", &prefillAttentionV4);
    m.def("prefill_attention_v5", &prefillAttentionV5);
    m.def("prefill_attention_v5b", &prefillAttentionV5B);
    m.def("prefill_attention_v6", &prefillAttentionV6);
    m.def("prefill_attention_v7", &prefillAttentionV7);
    m.def("prefill_attention_v8", &prefillAttentionV8);
    m.def("prefill_attention_v9", &prefillAttentionV9);
    m.def("prefill_attention_tune", &prefillAttentionTune);
    m.def("prefill_attention_final", &prefillAttentionFinal);
    m.def("gemm_final_config", &gemmFinalConfig);
    m.def("gemm_configs", &gemmConfigs);
    m.def("gemm_cublas", &gemmCublas);
    m.def("gemv_v0", &gemvV0);
    m.def("gemv_v1", &gemvV1);
    m.def("gemv_v2", &gemvV2);
    m.def("gemv_v3", &gemvV3);
    m.def("gemv_v4", &gemvV4);
    m.def("gemv_v5", &gemvV5);
    m.def("gemv_v6", &gemvV6);
    m.def("gemv_v7", &gemvV7);
    m.def("gemv_v8", &gemvV8);
    m.def("gemv_tune", &gemvTune);
    m.def("gemv_final", &gemvFinal);
    m.def("gemv_v7_split", &gemvV7Split);
    m.def("gemv_v8_split", &gemvV8Split);
}
