import csv
import random
import statistics
from pathlib import Path

import torch

from minillm.extension import (
    gemv_v2,
    gemv_v3,
    gemv_v4,
    gemv_v6,
    gemv_tune,
)

SHAPES = [
    (128, 896),
    (896, 896),
    (4864, 896),
    (896, 4864),
    (151936, 896),
    (4096, 4096),
    (11008, 4096),
    (4096, 11008),
    (32, 16384),
    (513, 897),
]

BLOCK_SIZES = (64, 128, 256, 512)
VECS = (1, 2, 4, 8)
ROWS_PER_WARP = (1, 2)

WARMUP = 10
GRAPH_OPS = 32
REPLAYS = 5
SAMPLES = 5

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "operators/gemv/ncu/final"
OUT.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
random.seed(42)

stream = torch.cuda.Stream()

CONFIGS = []

for B in BLOCK_SIZES:
    CONFIGS.append((B, 1, 0))

    for V in VECS:
        for R in ROWS_PER_WARP:
            CONFIGS.append((B, V, R))

assert len(CONFIGS) == 36

REFERENCES = {
    "v2": gemv_v2,
    "v3": gemv_v3,
    "v4": gemv_v4,
    "v6": gemv_v6,
}


def valid_config(W, X, K, V):
    alignment = V * 2

    return (
        K % V == 0
        and W.data_ptr() % alignment == 0
        and X.data_ptr() % alignment == 0
    )


def benchmark(fn):
    with torch.cuda.stream(stream):
        for _ in range(WARMUP):
            Y = fn()

    stream.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph, stream=stream):
        for _ in range(GRAPH_OPS):
            Y = fn()

    times = []

    with torch.cuda.stream(stream):
        for _ in range(2):
            graph.replay()

        stream.synchronize()

        for _ in range(SAMPLES):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record(stream)

            for _ in range(REPLAYS):
                graph.replay()

            end.record(stream)
            end.synchronize()

            us = (
                start.elapsed_time(end) * 1000
                / (GRAPH_OPS * REPLAYS)
            )

            times.append(us)

    return (
        statistics.median(times),
        min(times),
        max(times),
    )


FIELDS = [
    "N",
    "K",
    "impl",
    "block_size",
    "vec",
    "rows_per_warp",
    "median_us",
    "min_us",
    "max_us",
    "bandwidth_gbs",
    "gflops",
]

ALL_RESULTS = []

print("GPU:", torch.cuda.get_device_name())
print("Configurations:", len(CONFIGS))

with (OUT / "gemv_tuning_all.csv").open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()

    for N, K in SHAPES:
        print(f"\n========== N={N}, K={K} ==========")

        W = torch.randn(
            N, K, device="cuda", dtype=torch.float16
        )
        X = torch.randn(
            K, device="cuda", dtype=torch.float16
        )

        torch.cuda.synchronize()

        tasks = []

        for B, V, R in CONFIGS:
            if not valid_config(W, X, K, V):
                continue

            tasks.append(
                (
                    "tune", B, V, R,
                    lambda B=B, V=V, R=R:
                        gemv_tune(W, X, B, V, R)
                )
            )

        for name, fn in REFERENCES.items():
            tasks.append(
                (
                    name, 0, 0, 0,
                    lambda fn=fn: fn(W, X)
                )
            )

        random.shuffle(tasks)

        results = []

        for name, B, V, R, fn in tasks:
            us, min_us, max_us = benchmark(fn)

            bandwidth = (
                2 * (N * K + K + N) / (us * 1000)
            )

            gflops = 2 * N * K / (us * 1000)

            result = {
                "N": N,
                "K": K,
                "impl": name,
                "block_size": B,
                "vec": V,
                "rows_per_warp": R,
                "median_us": us,
                "min_us": min_us,
                "max_us": max_us,
                "bandwidth_gbs": bandwidth,
                "gflops": gflops,
            }

            results.append(result)
            ALL_RESULTS.append(result)

            writer.writerow(result)
            f.flush()

            print(
                f"{name:5s} "
                f"B={B:3d} V={V} R={R} "
                f"{us:10.3f} us"
            )

        tuned = sorted(
            [r for r in results if r["impl"] == "tune"],
            key=lambda r: r["median_us"],
        )

        refs = sorted(
            [r for r in results if r["impl"] != "tune"],
            key=lambda r: r["median_us"],
        )

        best = tuned[0]
        ref = refs[0]

        print("\n--- Top 5 configurations ---")

        for i, r in enumerate(tuned[:5], 1):
            print(
                f"{i}. "
                f"B={r['block_size']:3d} "
                f"V={r['vec']} "
                f"R={r['rows_per_warp']} "
                f"{r['median_us']:.3f} us"
            )

        print(
            f"Best reference: {ref['impl']} "
            f"{ref['median_us']:.3f} us"
        )

        print(
            f"Speedup: "
            f"{ref['median_us'] / best['median_us']:.4f}x"
        )

        del W, X


with (OUT / "gemv_tuning_top5.csv").open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()

    for N, K in SHAPES:
        results = [
            r for r in ALL_RESULTS
            if r["N"] == N
            and r["K"] == K
            and r["impl"] == "tune"
        ]

        results.sort(key=lambda r: r["median_us"])

        writer.writerows(results[:5])


print("\nTuning configurations:",
      sum(r["impl"] == "tune" for r in ALL_RESULTS))

print("Total benchmark records:", len(ALL_RESULTS))
print("Results saved to:", OUT)
