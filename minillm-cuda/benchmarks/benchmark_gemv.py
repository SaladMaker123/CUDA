import argparse
import statistics
import csv
from pathlib import Path

import torch

from benchmarks.gemv_common import (
    VERSIONS,
    REFERENCES,
    CASES,
    configure,
    make_inputs,
)

from benchmarks.tune_softmax_block import (
    benchmark as graph_benchmark,
)


def benchmark(fn, W, X, warmup=20, iterations=100):

    for _ in range(warmup):
        fn(W, X)

    torch.cuda.synchronize()

    times = []

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for _ in range(5):

        start.record()

        for _ in range(iterations):
            fn(W, X)

        end.record()
        end.synchronize()

        times.append(
            start.elapsed_time(end)
            * 1000.0 / iterations
        )

    return statistics.median(times)


def measure(fn, W, X, use_graph):

    if use_graph:
        return graph_benchmark(
            lambda x: fn(W, x),
            X,
        )

    return benchmark(fn, W, X)


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=list(VERSIONS),
        default="v0",
    )

    parser.add_argument(
        "--graph",
        action="store_true",
    )

    args = parser.parse_args()

    configure()

    fn = VERSIONS[args.version]

    mode = "graph" if args.graph else "event"

    results = []

    print("GPU:", torch.cuda.get_device_name())
    print("Dtype: FP16")
    print("Accumulation: FP32")
    print("Version:", args.version.upper())
    print("Benchmark:", mode)
    print("Time unit: us\n")

    header = (
        f"{'N':>8}"
        f"{'K':>8}"
        f"{'PyTorch':>12}"
        f"{'cuBLAS':>12}"
        f"{args.version.upper():>12}"
        f"{'vs Torch':>12}"
        f"{'vs BLAS':>12}"
        f"{'BLAS %':>11}"
        f"{'GB/s':>12}"
        f"{'GFLOPS':>12}"
    )

    print(header)
    print("-" * len(header))

    for N, K in CASES:

        W, X = make_inputs(N, K)

        tTorch = measure(
            REFERENCES["torch"],
            W, X, args.graph
        )

        tCublas = measure(
            REFERENCES["cublas"],
            W, X, args.graph
        )

        tCustom = measure(
            fn, W, X, args.graph
        )

        speedupTorch = tTorch / tCustom
        speedupCublas = tCublas / tCustom

        percent = speedupCublas * 100.0

        totalBytes = 2 * (N * K + K + N)
        totalFlops = 2 * N * K

        bandwidth = totalBytes / (tCustom * 1000.0)
        gflops = totalFlops / (tCustom * 1000.0)

        print(
            f"{N:8d}"
            f"{K:8d}"
            f"{tTorch:12.3f}"
            f"{tCublas:12.3f}"
            f"{tCustom:12.3f}"
            f"{speedupTorch:11.3f}x"
            f"{speedupCublas:11.3f}x"
            f"{percent:10.2f}%"
            f"{bandwidth:12.3f}"
            f"{gflops:12.3f}",
            flush=True,
        )

        results.append({
            "N": N,
            "K": K,
            "version": args.version,
            "mode": mode,
            "torch_us": tTorch,
            "cublas_us": tCublas,
            "custom_us": tCustom,
            "speedup_torch": speedupTorch,
            "speedup_cublas": speedupCublas,
            "cublas_percent": percent,
            "effective_bandwidth_gbs": bandwidth,
            "gflops": gflops,
        })

        del W, X

    root = Path(__file__).resolve().parents[2]

    output_dir = (
        root / "operators/gemv/ncu"
        / args.version
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        output_dir
        / f"benchmark_{args.version}_{mode}.csv"
    )

    with output.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nCSV saved: {output}")


if __name__ == "__main__":
    main()
