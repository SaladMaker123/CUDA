import argparse

import torch

from flashinfer.norm import rmsnorm as flashinfer_rmsnorm

from minillm.extension import get_extension, rmsnorm_v0, rmsnorm_v1, rmsnorm_v2, rmsnorm_v3, rmsnorm_v3b, rmsnorm_v4, rmsnorm_v5, rmsnorm


IMPLEMENTATIONS = {
    "v0": rmsnorm_v0,
    "v1": rmsnorm_v1,
    "v2": rmsnorm_v2,
    "v3": rmsnorm_v3,
    "v3b": rmsnorm_v3b,
    "v4": rmsnorm_v4,
    "v5_64": lambda X, W, eps: rmsnorm_v5(X, W, eps, 64),
    "v5_128": lambda X, W, eps: rmsnorm_v5(X, W, eps, 128),
    "v5_256": lambda X, W, eps: rmsnorm_v5(X, W, eps, 256),
    "v5_512": lambda X, W, eps: rmsnorm_v5(X, W, eps, 512),
    "final": rmsnorm,
    "flashinfer": flashinfer_rmsnorm,
}


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=IMPLEMENTATIONS.keys(),
        default="v0",
    )

    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--n", type=int, default=896)

    args = parser.parse_args()

    torch.manual_seed(42)

    get_extension()

    X = torch.randn(
        (args.m, args.n),
        device="cuda",
        dtype=torch.float16,
    )

    W = 0.5 + torch.rand(
        args.n,
        device="cuda",
        dtype=torch.float16,
    )

    EPS = 1e-6

    op = IMPLEMENTATIONS[args.version]

    # Warmup
    for _ in range(20):
        Y = op(X, W, EPS)

    torch.cuda.synchronize()

    print("Version:", args.version)
    print("Shape:", X.shape)
    print("Dtype:", X.dtype)

    # Start profiling
    torch.cuda.profiler.start()

    Y = op(X, W, EPS)

    torch.cuda.synchronize()

    # Stop profiling
    torch.cuda.profiler.stop()

    print("Profiling completed.")


if __name__ == "__main__":
    main()