import argparse

import torch

from flashinfer.activation import silu_and_mul
from minillm.extension import get_extension, swiglu_v0, swiglu_v1, swiglu_v2, swiglu_v3, swiglu_v4, swiglu_v5, swiglu


VERSIONS = {
    "v0": swiglu_v0,
    "v1": swiglu_v1,
    "v2": swiglu_v2,
    "v3": swiglu_v3,
    "v4": swiglu_v4,
    "v5": swiglu_v5,
    "final": swiglu,
}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=list(VERSIONS.keys()) + ["flashinfer"],
        default="v0",
    )

    parser.add_argument(
        "--m", type=int, default=1
    )

    parser.add_argument(
        "--n", type=int, default=4864
    )

    parser.add_argument(
        "--dtype",
        choices=["fp16", "fp32"],
        default="fp16",
    )

    parser.add_argument(
        "--warmup", type=int, default=20
    )

    parser.add_argument(
        "--block-size",
        type=int,
        choices=[64, 128, 256, 512],
        default=256,
    )

    parser.add_argument(
        "--vector-width",
        type=int,
        choices=[0, 1, 2, 4, 8],
        default=0,
    )

    args = parser.parse_args()

    if args.m <= 0 or args.n <= 0:
        parser.error("m and n must be positive")

    if args.warmup < 1:
        parser.error("warmup must be positive")

    if args.version == "flashinfer" and args.dtype != "fp16":
        parser.error("FlashInfer comparison requires FP16")

    dtype = (
        torch.float16
        if args.dtype == "fp16"
        else torch.float32
    )

    torch.manual_seed(42)

    if args.version != "flashinfer":
        get_extension()

    G = torch.randn(
        (args.m, args.n),
        device="cuda",
        dtype=dtype,
    )

    U = torch.randn_like(G)

    if args.version == "flashinfer":
        packed = torch.cat((G, U), dim=-1)

        fn = lambda: silu_and_mul(
            packed, enable_pdl=False
        )
    else:
        operator = VERSIONS[args.version]

        if args.version == "v5":
            fn = lambda: operator(
                G, U, args.block_size, args.vector_width
            )
        else:
            fn = lambda: operator(G, U)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Version:", args.version)
    print("Shape:", (args.m, args.n))
    print("Dtype:", dtype)

    # Warmup
    for _ in range(args.warmup):
        Y = fn()

    torch.cuda.synchronize()

    # Profile one operator invocation
    torch.cuda.profiler.start()

    Y = fn()

    torch.cuda.synchronize()

    torch.cuda.profiler.stop()

    print("Output shape:", tuple(Y.shape))
    print("Profiling completed.")


if __name__ == "__main__":
    main()
