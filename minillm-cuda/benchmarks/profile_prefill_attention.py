import argparse

import torch

from minillm import extension


B = 1
H_Q = 14
H_KV = 2
D = 64

WARMUP = 10


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        type=str,
        default="v0",
    )

    parser.add_argument(
        "--seq-len",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    S = args.seq_len

    if S <= 0:
        raise ValueError("Invalid sequence length")

    torch.manual_seed(42)

    fn = getattr(
        extension,
        f"prefill_attention_{args.version}",
    )

    Q = torch.randn(
        B, H_Q, S, D,
        device="cuda",
        dtype=torch.float16,
    )

    K = torch.randn(
        B, H_KV, S, D,
        device="cuda",
        dtype=torch.float16,
    )

    V = torch.randn(
        B, H_KV, S, D,
        device="cuda",
        dtype=torch.float16,
    )

    print("========== Prefill Attention Profile ==========")
    print("GPU:", torch.cuda.get_device_name())
    print("Version:", args.version)
    print("Q:", tuple(Q.shape))
    print("K:", tuple(K.shape))
    print("V:", tuple(V.shape))
    print("Causal: True")
    print("Warmup:", WARMUP)

    # Initialize extension and cuBLAS.
    # Exclude all warmup kernels from profiling.
    for _ in range(WARMUP):

        O = fn(Q, K, V, True)

    torch.cuda.synchronize()

    print("Profiling started", flush=True)

    # Profile one complete Attention invocation.
    with torch.cuda.profiler.profile():

        O = fn(Q, K, V, True)

        torch.cuda.synchronize()

    print("Profiling finished", flush=True)
    print("Output:", tuple(O.shape))


if __name__ == "__main__":
    main()