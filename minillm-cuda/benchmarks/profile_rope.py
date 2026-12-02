import argparse

import torch

from minillm.extension import get_extension
from tests.test_rope import VERSIONS, make_inputs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=list(VERSIONS.keys()) + ["flashinfer"],
        default="v0",
    )

    parser.add_argument("--t", type=int, default=1)
    parser.add_argument("--hq", type=int, default=14)
    parser.add_argument("--hk", type=int, default=2)
    parser.add_argument("--d", type=int, default=64)

    parser.add_argument(
        "--dtype",
        choices=["fp16", "fp32"],
        default="fp16",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    if min(args.t, args.hq, args.hk, args.d) <= 0:
        parser.error("Tensor dimensions must be positive")

    if args.d % 2 != 0:
        parser.error("Head dimension must be even")

    if args.warmup < 1:
        parser.error("Warmup must be positive")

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

    Q, K, Cos, Sin = make_inputs(
        args.t,
        args.hq,
        args.hk,
        args.d,
        dtype,
    )

    if args.version == "flashinfer":
        from flashinfer.rope import apply_rope_with_cos_sin_cache

        positions = torch.arange(
            args.t,
            device="cuda",
            dtype=torch.int64,
        )

        query = Q.view(args.t, args.hq * args.d)
        key = K.view(args.t, args.hk * args.d)

        cache = torch.cat(
            (Cos.float(), Sin.float()),
            dim=-1,
        ).contiguous()

        fn = lambda: apply_rope_with_cos_sin_cache(
            positions,
            query,
            key,
            args.d,
            cache,
            is_neox=True,
        )

    else:
        operator = VERSIONS[args.version]

        fn = lambda: operator(Q, K, Cos, Sin)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Version:", args.version)
    print("Q shape:", tuple(Q.shape))
    print("K shape:", tuple(K.shape))
    print("Dtype:", dtype)

    # Warmup
    for _ in range(args.warmup):
        QOut, KOut = fn()

    torch.cuda.synchronize()

    # Profile one operator invocation
    torch.cuda.profiler.start()

    QOut, KOut = fn()

    torch.cuda.synchronize()

    torch.cuda.profiler.stop()

    print("Q output shape:", tuple(QOut.shape))
    print("K output shape:", tuple(KOut.shape))
    print("Profiling completed.")


if __name__ == "__main__":
    main()
