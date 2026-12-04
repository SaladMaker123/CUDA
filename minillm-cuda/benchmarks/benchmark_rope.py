import argparse
import statistics

import torch
import flashinfer

from flashinfer.rope import apply_rope_with_cos_sin_cache

from minillm.extension import get_extension, rope_v0, rope_v1, rope_v2, rope_v3, rope_v3_b32, rope_v4, rope_v5

from tests.test_rope import make_inputs, rotate_half


from minillm.extension import rope_final


VERSIONS = {
    "v0": rope_v0,
    "v1": rope_v1,
    "v2": rope_v2,
    "v3": rope_v3,
    "v3_b32": rope_v3_b32,
    "v4": rope_v4,
    "v5": rope_v5,
    "final": rope_final,
}


TOKEN_COUNTS = [
    1,
    37,
    128,
    512,
    2048,
    4096,
]

HEAD_DIMS = [
    64,
    128,
]


# PyTorch baseline
def pytorch_rope(Q, K, Cos, Sin):
    QOut = Q * Cos + rotate_half(Q) * Sin
    KOut = K * Cos + rotate_half(K) * Sin

    return QOut, KOut


# CUDA Event benchmark
def benchmark(fn, warmup, repeat):
    # Warmup
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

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


# Normalized effective bandwidth
def effective_bandwidth(T, Hq, Hk, D, element_size, time_us):
    qk_bytes = 2 * T * (Hq + Hk) * D * element_size

    cs_bytes = T * D * element_size

    total_bytes = qk_bytes + cs_bytes

    return total_bytes / (time_us * 1000.0)


# Benchmark one shape
def benchmark_shape(T, Hq, Hk, D, dtype, versions, warmup, repeat):
    Q, K, Cos, Sin = make_inputs(
        T, Hq, Hk, D, dtype
    )

    # Prepare PyTorch coefficients
    # Excluded from timing
    CosTorch = torch.cat(
        (Cos, Cos), dim=-1
    ).unsqueeze(1)

    SinTorch = torch.cat(
        (Sin, Sin), dim=-1
    ).unsqueeze(1)

    methods = {
        "PyTorch": lambda: pytorch_rope(
            Q, K, CosTorch, SinTorch
        ),
    }

    # Prepare FlashInfer inputs
    # Excluded from timing
    if dtype == torch.float16:
        positions = torch.arange(
            T,
            device="cuda",
            dtype=torch.int64,
        )

        query = Q.view(T, Hq * D)
        key = K.view(T, Hk * D)

        cache = torch.cat(
            (Cos.float(), Sin.float()),
            dim=-1,
        ).contiguous()

        methods["FlashInfer"] = (
            lambda: apply_rope_with_cos_sin_cache(
                positions,
                query,
                key,
                D,
                cache,
                is_neox=True,
            )
        )

    # Custom CUDA operators
    for name in versions:
        fn = VERSIONS[name]

        methods[name.upper()] = (
            lambda fn=fn: fn(Q, K, Cos, Sin)
        )

    results = {}

    for name, fn in methods.items():
        median_us, mean_us = benchmark(
            fn, warmup, repeat
        )

        results[name] = (
            median_us,
            mean_us,
        )

    pytorch_time = results["PyTorch"][0]

    print(
        f"\nT = {T}, Hq = {Hq}, "
        f"Hk = {Hk}, D = {D}"
    )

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
            T,
            Hq,
            Hk,
            D,
            Q.element_size(),
            median_us,
        )

        speedup = pytorch_time / median_us

        print(
            f"{name:<14}"
            f"{median_us:>14.3f}"
            f"{mean_us:>14.3f}"
            f"{bw:>14.2f}"
            f"{speedup:>11.3f}x"
        )

    # Custom vs FlashInfer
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

    args = parser.parse_args()

    if args.warmup < 1 or args.repeat < 1:
        parser.error(
            "warmup and repeat must be positive"
        )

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
        dtypes = [
            torch.float16,
            torch.float32,
        ]

    print("\n========== RoPE Benchmark ==========")

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("FlashInfer:", flashinfer.__version__)
    print("Warmup:", args.warmup)
    print("Repeat:", args.repeat)
    print("Versions:", versions)

    Hq = 14
    Hk = 2

    for dtype in dtypes:
        print(f"\n========== {dtype} ==========")

        for D in HEAD_DIMS:
            for T in TOKEN_COUNTS:
                benchmark_shape(
                    T,
                    Hq,
                    Hk,
                    D,
                    dtype,
                    versions,
                    args.warmup,
                    args.repeat,
                )

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
