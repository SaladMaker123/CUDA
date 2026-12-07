import argparse
import torch

from benchmarks.gemv_common import (
    VERSIONS,
    REFERENCES,
    configure,
    make_inputs,
)


IMPLEMENTATIONS = {
    **REFERENCES,
    **VERSIONS,
}


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--impl",
        choices=list(IMPLEMENTATIONS),
        required=True,
    )

    parser.add_argument(
        "--n", type=int, required=True
    )

    parser.add_argument(
        "--k", type=int, required=True
    )

    args = parser.parse_args()

    configure()

    W, X = make_inputs(args.n, args.k)

    fn = IMPLEMENTATIONS[args.impl]

    # Warmup
    for _ in range(20):
        fn(W, X)

    torch.cuda.synchronize()

    # Profile one invocation
    with torch.cuda.profiler.profile():

        Y = fn(W, X)

        torch.cuda.synchronize()

    print(
        f"Profile completed: {args.impl}, "
        f"N={args.n}, K={args.k}"
    )


if __name__ == "__main__":
    main()
