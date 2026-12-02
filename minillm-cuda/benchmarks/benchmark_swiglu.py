import argparse
import statistics

import torch
import torch.nn.functional as F
import flashinfer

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

SHAPES = [
    (1, 4864),
    (37, 4864),
    (128, 4864),
    (512, 4864),
    (2048, 4864),
    (4096, 4864),

    (1, 4096),
    (128, 4096),
    (2048, 4096),

    (1, 8192),
    (128, 8192),
    (2048, 8192),
]


def pytorch_swiglu(G, U):
    return F.silu(G) * U


def benchmark(fn, warmup, repeat):
    # Warmup
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    # CUDA Events
    starts = [
        torch.cuda.Event(enable_timing=True)
        for _ in range(repeat)
    ]

    ends = [
        torch.cuda.Event(enable_timing=True)
        for _ in range(repeat)
    ]

    # Benchmark
    for i in range(repeat):
        starts[i].record()

        fn()

        ends[i].record()

    torch.cuda.synchronize()

    times = [
        starts[i].elapsed_time(ends[i]) * 1000.0
        for i in range(repeat)
    ]

    return statistics.median(times), statistics.mean(times)


def effective_bandwidth(M, N, element_size, time_us):
    total_bytes = 3 * M * N * element_size

    return total_bytes / (time_us * 1000.0)


def benchmark_shape(M, N, dtype, versions, warmup, repeat, tune=False):
    G = torch.randn(
        (M, N), device="cuda", dtype=dtype
    )

    U = torch.randn_like(G)

    methods = {
        "PyTorch": lambda: pytorch_swiglu(G, U),
    }

    # FlashInfer supports FP16 in our comparison.
    # Concatenation is excluded from timing.
    if dtype == torch.float16:
        packed = torch.cat((G, U), dim=-1)

        methods["FlashInfer"] = lambda: silu_and_mul(
            packed, enable_pdl=False
        )

    for name in versions:
        fn = VERSIONS[name]

        methods[name.upper()] = (
            lambda fn=fn: fn(G, U)
        )

    if tune:
        widths = (
            [1, 2, 8]
            if dtype == torch.float16
            else [1, 4]
        )

        for block in [64, 128, 256, 512]:
            for width in widths:
                name = f"V5_B{block}_V{width}"

                methods[name] = (
                    lambda b=block, v=width:
                    swiglu_v5(G, U, b, v)
                )

    results = {}

    for name, fn in methods.items():
        median_us, mean_us = benchmark(
            fn, warmup, repeat
        )

        results[name] = (median_us, mean_us)

    pytorch_time = results["PyTorch"][0]

    print(f"\nM = {M}, N = {N}")

    print(
        f"{'Method':<14}"
        f"{'Median(us)':>14}"
        f"{'Mean(us)':>14}"
        f"{'BW(GB/s)':>14}"
        f"{'Speedup':>12}"
    )

    print("-" * 68)

    for name, (median_us, mean_us) in results.items():
        bw = effective_bandwidth(
            M, N, G.element_size(), median_us
        )

        speedup = pytorch_time / median_us

        print(
            f"{name:<14}"
            f"{median_us:>14.3f}"
            f"{mean_us:>14.3f}"
            f"{bw:>14.2f}"
            f"{speedup:>11.3f}x"
        )

    if tune:
        candidates = {
            name: times[0]
            for name, times in results.items()
            if name.startswith("V5_B")
        }

        ranked = sorted(
            candidates.items(),
            key=lambda item: item[1]
        )

        print("\nTop 3 V5 configurations:")

        for name, time_us in ranked[:3]:
            print(f"{name:<16} {time_us:.3f} us")

    if "FlashInfer" in results:
        flashinfer_time = results["FlashInfer"][0]

        for name in versions:
            custom_time = results[name.upper()][0]

            ratio = flashinfer_time / custom_time

            print(
                f"{name.upper()} vs FlashInfer: "
                f"{ratio:.3f}x"
            )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=["all"] + list(VERSIONS.keys()),
        default="all",
    )

    parser.add_argument(
        "--dtype",
        choices=["all", "fp16", "fp32"],
        default="all",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--repeat",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--tune",
        action="store_true",
        help="Benchmark all V5 parameter configurations",
    )

    args = parser.parse_args()

    if args.warmup < 1 or args.repeat < 1:
        parser.error("warmup and repeat must be positive")

    torch.manual_seed(42)

    get_extension()

    if args.version == "all":
        versions = list(VERSIONS.keys())
    else:
        versions = [args.version]

    if args.dtype == "fp16":
        dtypes = [torch.float16]
    elif args.dtype == "fp32":
        dtypes = [torch.float32]
    else:
        dtypes = [torch.float16, torch.float32]

    print("\n========== SwiGLU Benchmark ==========")
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("FlashInfer:", flashinfer.__version__)
    print("Warmup:", args.warmup)
    print("Repeat:", args.repeat)
    print("Versions:", versions)

    for dtype in dtypes:
        print(f"\n========== {dtype} ==========")

        for M, N in SHAPES:
            benchmark_shape(
                M,
                N,
                dtype,
                versions,
                args.warmup,
                args.repeat,
                args.tune,
            )

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
