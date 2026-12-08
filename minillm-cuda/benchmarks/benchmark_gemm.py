import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from minillm.extension import (
    gemm_v0,
    gemm_cublas,
)

from benchmarks.cache_control import (
    MODES,
    L2CacheEvictor,
    benchmark,
    probe_cache,
)


VERSIONS = {
    "v0": gemm_v0,
}

REFERENCES = {
    "torch": F.linear,
    "cublas": gemm_cublas,
}


# Qwen2.5 Linear Shapes: (N, K)
QWEN_SHAPES = [
    (128, 896),
    (896, 896),
    (4864, 896),
    (896, 4864),
]

TOKEN_COUNTS = [
    1, 16, 37, 64,
    128, 256, 512, 1024,
]

CASES = [
    (M, N, K)
    for M in TOKEN_COUNTS
    for N, K in QWEN_SHAPES
]

# LM Head
CASES += [
    (1, 151936, 896),
    (37, 151936, 896),
    (128, 151936, 896),
]


QUICK_CASES = [
    (37, 128, 896),
    (37, 896, 896),
    (128, 4864, 896),
    (37, 896, 4864),
    (37, 151936, 896),
]


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT / "operators/gemm/inference/results"
)


def make_inputs(M, N, K):

    X = torch.randn(
        (M, K),
        device="cuda",
        dtype=torch.float16,
    ) * 0.2

    W = torch.randn(
        (N, K),
        device="cuda",
        dtype=torch.float16,
    ) * 0.2

    return X, W


def calculate_tflops(M, N, K, us):

    return 2.0 * M * N * K / (us * 1e6)


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=list(VERSIONS),
        default="v0",
    )

    parser.add_argument(
        "--mode",
        choices=["all", *MODES],
        default="all",
    )

    parser.add_argument(
        "--flush-mib",
        type=int,
        default=192,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    parser.add_argument(
        "--probe-only",
        action="store_true",
    )

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("--iterations must be positive")

    torch.manual_seed(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cuda.matmul.\
        allow_fp16_reduced_precision_reduction = False

    modes = (
        MODES
        if args.mode == "all"
        else [args.mode]
    )

    cases = (
        QUICK_CASES
        if args.quick
        else CASES
    )

    evictor = None

    if args.probe_only or "cold_event" in modes:

        evictor = L2CacheEvictor(
            args.flush_mib
        )

        probe_cache(evictor)

    if args.probe_only:
        return

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fn = VERSIONS[args.version]

    # Load extension before timing
    X, W = make_inputs(128, 128, 128)

    fn(X, W)
    gemm_cublas(X, W)
    F.linear(X, W)

    torch.cuda.synchronize()

    del X, W

    print("========== GEMM Benchmark ==========")
    print("GPU:", torch.cuda.get_device_name())
    print("Version:", args.version)
    print("Input: FP16")
    print("Accumulation: FP32")
    print("Output: FP16")
    print("Modes:", ", ".join(modes))
    print("Cases:", len(cases))
    print("Time unit: us")

    results = []

    header = (
        f"{'Mode':>12}"
        f"{'M':>6}"
        f"{'N':>8}"
        f"{'K':>6}"
        f"{'Torch':>12}"
        f"{'cuBLAS':>12}"
        f"{'Custom':>12}"
        f"{'Speedup':>10}"
        f"{'TFLOPS':>10}"
    )

    print("\n" + header)
    print("-" * len(header))

    for M, N, K in cases:

        X, W = make_inputs(M, N, K)

        for mode in modes:

            tasks = {
                "torch": lambda: REFERENCES["torch"](X, W),
                "cublas": lambda: REFERENCES["cublas"](X, W),
                "custom": lambda: fn(X, W),
            }

            times = {}

            for name, task in tasks.items():

                times[name] = benchmark(
                    task,
                    mode,
                    evictor=evictor,
                    iterations=args.iterations,
                )

            tTorch = times["torch"]
            tCublas = times["cublas"]
            tCustom = times["custom"]

            speedup = tCublas / tCustom

            tflops = calculate_tflops(
                M, N, K, tCustom
            )

            print(
                f"{mode:>12}"
                f"{M:6d}"
                f"{N:8d}"
                f"{K:6d}"
                f"{tTorch:12.3f}"
                f"{tCublas:12.3f}"
                f"{tCustom:12.3f}"
                f"{speedup:9.3f}x"
                f"{tflops:10.3f}",
                flush=True,
            )

            results.append({
                "version": args.version,
                "mode": mode,
                "M": M,
                "N": N,
                "K": K,
                "torch_us": tTorch,
                "cublas_us": tCublas,
                "custom_us": tCustom,
                "speedup_vs_torch": tTorch / tCustom,
                "speedup_vs_cublas": speedup,
                "custom_tflops": tflops,
                "flush_mib": (
                    args.flush_mib
                    if mode == "cold_event"
                    else 0
                ),
            })

        del X, W

    suffix = "_quick" if args.quick else ""

    output = OUTPUT_DIR / (
        f"gemm_{args.version}_{args.mode}{suffix}.csv"
    )

    with output.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0]),
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved:", output)


if __name__ == "__main__":
    main()
