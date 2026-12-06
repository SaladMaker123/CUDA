import argparse
import torch

from minillm.extension import softmax_v0, softmax_v1, softmax_v2, softmax_v3, softmax_v4, softmax_v5, softmax_v6, softmax_v7, softmax_final
from minillm.softmax_reference import softmax_oneflow


IMPLEMENTATIONS = {
    "torch": lambda X: torch.softmax(X, dim=-1),
    "oneflow": softmax_oneflow,
    "v0": softmax_v0,
    "v1": softmax_v1,
    "v2": softmax_v2,
    "v3": softmax_v3,
    "v4": softmax_v4,
    "v5": softmax_v5,
    "v6": softmax_v6,
    "v7": softmax_v7,
    "final": softmax_final,
}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--impl",
        choices=list(IMPLEMENTATIONS),
        required=True,
    )

    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)

    args = parser.parse_args()

    torch.manual_seed(42)

    X = torch.randn(
        args.m,
        args.n,
        device="cuda",
        dtype=torch.float16,
    )

    fn = IMPLEMENTATIONS[args.impl]

    for _ in range(20):
        fn(X)

    torch.cuda.synchronize()

    with torch.cuda.profiler.profile():
        Y = fn(X)
        torch.cuda.synchronize()

    print(
        f"Profile completed: {args.impl}, "
        f"M={args.m}, N={args.n}"
    )


if __name__ == "__main__":
    main()
