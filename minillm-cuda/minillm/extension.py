import torch
from pathlib import Path
from functools import lru_cache
from torch.utils.cpp_extension import load

ROOT_DIR = Path(__file__).resolve().parents[2]

SOURCES = [
    ROOT_DIR / "minillm-cuda/csrc/bindings.cpp",
    ROOT_DIR / "operators/vector_add/vector_add.cu",
    ROOT_DIR / "operators/rmsnorm/rmsnorm_v0.cu",
    ROOT_DIR / "operators/rmsnorm/rmsnorm_v1.cu",
    ROOT_DIR / "operators/rmsnorm/rmsnorm_v2.cu",
    ROOT_DIR / "operators/rmsnorm/rmsnorm_v3.cu",
    ROOT_DIR / "operators/rmsnorm/rmsnorm_v3b.cu",
    ROOT_DIR / "operators/rmsnorm/rmsnorm_v4.cu",
    ROOT_DIR / "operators/rmsnorm/rmsnorm_v5.cu",
    ROOT_DIR / "operators/swiglu/swiglu_v0.cu",
    ROOT_DIR / "operators/swiglu/swiglu_v1.cu",
    ROOT_DIR / "operators/swiglu/swiglu_v2.cu",
    ROOT_DIR / "operators/swiglu/swiglu_v3.cu",
    ROOT_DIR / "operators/swiglu/swiglu_v4.cu",
    ROOT_DIR / "operators/swiglu/swiglu_v5.cu",
    ROOT_DIR / "operators/rope/rope_v0.cu",
    ROOT_DIR / "operators/rope/rope_v1.cu",
    ROOT_DIR / "operators/rope/rope_v2.cu",
    ROOT_DIR / "operators/rope/rope_v3.cu",
    ROOT_DIR / "operators/rope/rope_v4.cu",
    ROOT_DIR / "operators/rope/rope_v5.cu",
    ROOT_DIR / "operators/rope/rope_final.cu",
    ROOT_DIR / "operators/softmax/softmax_v0.cu",
    ROOT_DIR / "operators/softmax/softmax_v1.cu",
    ROOT_DIR / "operators/softmax/softmax_v2.cu",
    ROOT_DIR / "operators/softmax/softmax_v3.cu",
    ROOT_DIR / "operators/softmax/softmax_v4.cu",
    ROOT_DIR / "operators/softmax/softmax_v5.cu",
    ROOT_DIR / "operators/softmax/softmax_v6.cu",
    ROOT_DIR / "operators/softmax/softmax_v7.cu",
    ROOT_DIR / "operators/softmax/softmax_final.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_v0.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_v1.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_v2.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_v3.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_v4.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_v5.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_v5b.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_v6.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_v7.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_v8.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_v9.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_tune.cu",
    ROOT_DIR / "operators/prefill_attention/prefill_attention_final.cu",
    ROOT_DIR / "operators/gemv/reference/gemv_cublas.cu",
    ROOT_DIR / "operators/gemv/gemv_v0.cu",
    ROOT_DIR / "operators/gemv/gemv_v1.cu",
    ROOT_DIR / "operators/gemv/gemv_v2.cu",
    ROOT_DIR / "operators/gemv/gemv_v3.cu",
    ROOT_DIR / "operators/gemv/gemv_v4.cu",
    ROOT_DIR / "operators/gemv/gemv_v5.cu",
    ROOT_DIR / "operators/gemv/gemv_v6.cu",
    ROOT_DIR / "operators/gemv/gemv_v7.cu",
    ROOT_DIR / "operators/gemv/gemv_v8.cu",
    ROOT_DIR / "operators/gemv/gemv_final.cu",
    ROOT_DIR / "operators/gemm/inference/gemm_v0.cu",
    ROOT_DIR / "operators/gemm/inference/gemm_final.cu",
    ROOT_DIR / "operators/gemm/inference/reference/gemm_cublas.cu",
]


@lru_cache(maxsize=1)
def get_extension():
    return load(
        name="minillm_cuda",
        sources=[str(path) for path in SOURCES],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        extra_ldflags=["-lcublas"],
        with_cuda=True,
        verbose=True,
    )


def vector_add(A, B):
    return get_extension().vector_add(A, B)


def rmsnorm_v0(X, W, eps=1e-6):
    return get_extension().rmsnorm_v0(X, W, eps)


def rmsnorm_v1(X, W, eps=1e-6):
    return get_extension().rmsnorm_v1(X, W, eps)


def rmsnorm_v2(X, W, eps=1e-6):
    return get_extension().rmsnorm_v2(X, W, eps)


def rmsnorm_v3(X, W, eps=1e-6):
    return get_extension().rmsnorm_v3(X, W, eps)


def rmsnorm_v3b(X, W, eps=1e-6):
    return get_extension().rmsnorm_v3b(X, W, eps)


def rmsnorm_v4(X, W, eps=1e-6):
    return get_extension().rmsnorm_v4(X, W, eps)


def rmsnorm_v5(X, W, eps=1e-6, block_size=256):
    return get_extension().rmsnorm_v5(
        X, W, eps, block_size
    )


def select_rmsnorm_block_size(X):
    if (
        X.dtype == torch.float16
        and X.dim() >= 1
        and X.size(-1) == 896
        and X.numel() > 896
    ):
        return 128

    return 256


def rmsnorm(X, W, eps=1e-6):
    block_size = select_rmsnorm_block_size(X)

    return rmsnorm_v5(X, W, eps, block_size)


def swiglu_v0(G, U):
    return get_extension().swiglu_v0(G, U)


def swiglu_v1(G, U):
    return get_extension().swiglu_v1(G, U)


def swiglu_v2(G, U):
    return get_extension().swiglu_v2(G, U)


def swiglu_v3(G, U):
    return get_extension().swiglu_v3(G, U)


def swiglu_v4(G, U):
    return get_extension().swiglu_v4(G, U)


def swiglu_v5(G, U, block_size=256, vector_width=0):
    return get_extension().swiglu_v5(
        G, U, block_size, vector_width
    )


def select_swiglu_config(G):
    return get_extension().select_swiglu_config(G)


def swiglu(G, U):
    return get_extension().swiglu(G, U)


def rope_v0(Q, K, Cos, Sin):
    return get_extension().rope_v0(Q, K, Cos, Sin)


def rope_v2(Q, K, Cos, Sin):
    return get_extension().rope_v2(Q, K, Cos, Sin)


if __name__ == "__main__":
    module = get_extension()

    print("\nCUDA extension loaded successfully.")
    print("Module path:", module.__file__)
    print("Vector Add available:", hasattr(module, "vector_add"))
    print("RMSNorm V0 available:", hasattr(module, "rmsnorm_v0"))
    print("RMSNorm V1 available:", hasattr(module, "rmsnorm_v1"))
    print("RMSNorm V2 available:", hasattr(module, "rmsnorm_v2"))
    print("RMSNorm V3 available:", hasattr(module, "rmsnorm_v3"))
    print("RMSNorm V3-B available:", hasattr(module, "rmsnorm_v3b"))
    print("RMSNorm V4 available:", hasattr(module, "rmsnorm_v4"))
    print("RMSNorm V5 available:", hasattr(module, "rmsnorm_v5"))
    print("SwiGLU V0 available:", hasattr(module, "swiglu_v0"))
    print("SwiGLU V1 available:", hasattr(module, "swiglu_v1"))
    print("SwiGLU V2 available:", hasattr(module, "swiglu_v2"))
    print("SwiGLU V3 available:", hasattr(module, "swiglu_v3"))
    print("SwiGLU V4 available:", hasattr(module, "swiglu_v4"))
    print("SwiGLU V5 available:", hasattr(module, "swiglu_v5"))
    print("SwiGLU Final available:", hasattr(module, "swiglu"))
    print("RoPE V0 available:", hasattr(module, "rope_v0"))


def rope_v1(Q, K, Cos, Sin):
    return get_extension().rope_v1(Q, K, Cos, Sin)


def rope_v3(Q, K, Cos, Sin):
    return get_extension().rope_v3(Q, K, Cos, Sin)


def rope_v3_b32(Q, K, Cos, Sin):
    return get_extension().rope_v3_b32(Q, K, Cos, Sin)


def rope_v4(Q, K, Cos, Sin):
    return get_extension().rope_v4(Q, K, Cos, Sin)


def rope_v5(Q, K, Cos, Sin):
    return get_extension().rope_v5(Q, K, Cos, Sin)


def rope_v3_with_block_size(Q, K, Cos, Sin, block_size):
    return get_extension().rope_v3_with_block_size(
        Q, K, Cos, Sin, block_size
    )


def rope_final(Q, K, Cos, Sin):
    return get_extension().rope_final(Q, K, Cos, Sin)


def softmax_v0(X):
    return get_extension().softmax_v0(X)


def softmax_v1(X):
    return get_extension().softmax_v1(X)


def softmax_v2(X):
    return get_extension().softmax_v2(X)


def softmax_v3(X):
    return get_extension().softmax_v3(X)


def softmax_v4(X):
    return get_extension().softmax_v4(X)


def softmax_v5(X):
    return get_extension().softmax_v5(X)


def softmax_v6(X):
    return get_extension().softmax_v6(X)


def softmax_v7(X):
    return get_extension().softmax_v7(X)


def softmax_final(X):
    return get_extension().softmax_final(X)


def gemv_v0(W, X):
    return get_extension().gemv_v0(W, X)


def gemv_v1(W, X):
    return get_extension().gemv_v1(W, X)


def gemv_v2(W, X):
    return get_extension().gemv_v2(W, X)


def gemv_v3(W, X):
    return get_extension().gemv_v3(W, X)


def gemv_v4(W, X):
    return get_extension().gemv_v4(W, X)


def gemv_v5(W, X):
    return get_extension().gemv_v5(W, X)


def gemv_v6(W, X):
    return get_extension().gemv_v6(W, X)


def gemv_v7(W, X):
    return get_extension().gemv_v7(W, X)


def gemv_v8(W, X):
    return get_extension().gemv_v8(W, X)


def gemv_final(W, X):
    return get_extension().gemv_final(W, X)


def gemv_tune(W, X, blockSize, vec, rowsPerWarp):
    return get_extension().gemv_tune(W, X, blockSize, vec, rowsPerWarp)


def gemv_v7_split(W, X, splitK):
    return get_extension().gemv_v7_split(W, X, splitK)


def gemv_v8_split(W, X, splitK):
    return get_extension().gemv_v8_split(W, X, splitK)


def gemv_cublas(W, X):
    return get_extension().gemv_cublas(W, X)


def gemm_v0(X, W):
    return get_extension().gemm_v0(X, W)


def gemm_cublas(X, W):
    return get_extension().gemm_cublas(X, W)


def gemm_tune(X, W, config_id):
    return get_extension().gemm_tune(
        X, W, config_id
    )


def gemm_configs():
    return get_extension().gemm_configs()


def gemm_split_tune(X, W, config_id, split_k):
    return get_extension().gemm_split_tune(
        X, W, config_id, split_k
    )


def gemm_final(X, W):
    return get_extension().gemm_final(X, W)


def gemm_final_config(M, N, K):
    return get_extension().gemm_final_config(M, N, K)


def prefill_attention_v0(Q, K, V, causal=True):
    return get_extension().prefill_attention_v0(
        Q, K, V, causal
    )


def prefill_attention_v1(Q, K, V, causal=True):
    return get_extension().prefill_attention_v1(
        Q, K, V, causal
    )


def prefill_attention_v2(Q, K, V, causal=True):
    return get_extension().prefill_attention_v2(
        Q, K, V, causal
    )


def prefill_attention_v3(Q, K, V, causal=True):
    return get_extension().prefill_attention_v3(
        Q, K, V, causal
    )


def prefill_attention_v4(Q, K, V, causal=True):
    return get_extension().prefill_attention_v4(
        Q, K, V, causal
    )


def prefill_attention_v5(Q, K, V, causal=True):
    return get_extension().prefill_attention_v5(
        Q, K, V, causal
    )


def prefill_attention_v5b(Q, K, V, causal=True):
    return get_extension().prefill_attention_v5b(
        Q, K, V, causal
    )


def prefill_attention_v6(Q, K, V, causal=True):
    return get_extension().prefill_attention_v6(
        Q, K, V, causal
    )


def prefill_attention_v7(Q, K, V, causal=True):
    return get_extension().prefill_attention_v7(
        Q, K, V, causal
    )


def prefill_attention_v8(Q, K, V, causal=True):
    return get_extension().prefill_attention_v8(Q, K, V, causal)


def prefill_attention_v9(Q, K, V, causal=True):
    return get_extension().prefill_attention_v9(Q, K, V, causal)


def prefill_attention_tune(Q, K, V, causal=True, config_id=0):
    return get_extension().prefill_attention_tune(
        Q, K, V, causal, config_id
    )


def prefill_attention_final(Q, K, V, causal=True):
    return get_extension().prefill_attention_final(
        Q, K, V, causal
    )
