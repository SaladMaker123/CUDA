import csv
import random
import statistics
from pathlib import Path

import torch
from minillm.extension import gemv_final, gemv_tune

torch.manual_seed(42)
random.seed(42)

SHAPES = [
    (64, 16384),
    (65, 16384),
    (256, 1024),
    (257, 1024),
    (1024, 2048),
    (2048, 1024),
    (2048, 8192),
    (8192, 2048),
    (32768, 1024),
    (1025, 1023),
]

SHAPES += [(128, 16384), (129, 16384), (128, 8184), (128, 8192), (1024, 1024), (1025, 1024), (2049, 1024), (1024, 2056)]

CONFIGS = []

for B in (64, 128, 256, 512):
    CONFIGS.append((B, 1, 0))

    for V in (1, 2, 4, 8):
        for R in (1, 2):
            CONFIGS.append((B, V, R))

OUT = (
    Path(__file__).resolve().parents[2]
    / "operators/gemv/ncu/final"
)

OUT.mkdir(parents=True, exist_ok=True)

stream = torch.cuda.Stream()


def benchmark(fn):
    with torch.cuda.stream(stream):
        for _ in range(10):
            Y = fn()

    stream.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph, stream=stream):
        for _ in range(32):
            Y = fn()

    times = []

    with torch.cuda.stream(stream):
        for _ in range(2):
            graph.replay()

        stream.synchronize()

        for _ in range(5):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record(stream)

            for _ in range(5):
                graph.replay()

            end.record(stream)
            end.synchronize()

            times.append(
                start.elapsed_time(end) * 1000 / 160
            )

    return statistics.median(times)


fields = [
    "N", "K",
    "final_us", "best_us",
    "best_block", "best_vec", "best_rows",
    "overhead_pct",
]

with (OUT / "gemv_dispatch.csv").open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for N, K in SHAPES:
        W = torch.randn(
            N, K, device="cuda", dtype=torch.float16
        )

        X = torch.randn(
            K, device="cuda", dtype=torch.float16
        )

        torch.cuda.synchronize()

        tasks = [
            ("final", 0, 0, 0, lambda: gemv_final(W, X))
        ]

        for B, V, R in CONFIGS:
            if K % V != 0:
                continue

            if W.data_ptr() % (V * 2) != 0:
                continue

            if X.data_ptr() % (V * 2) != 0:
                continue

            tasks.append((
                "tune", B, V, R,
                lambda B=B, V=V, R=R:
                    gemv_tune(W, X, B, V, R)
            ))

        random.shuffle(tasks)

        results = []

        for name, B, V, R, fn in tasks:
            us = benchmark(fn)
            results.append((name, B, V, R, us))

        final_us = next(
            r[4] for r in results if r[0] == "final"
        )

        best = min(
            (r for r in results if r[0] == "tune"),
            key=lambda r: r[4]
        )

        _, B, V, R, best_us = best

        overhead = (
            final_us / best_us - 1
        ) * 100

        writer.writerow({
            "N": N,
            "K": K,
            "final_us": final_us,
            "best_us": best_us,
            "best_block": B,
            "best_vec": V,
            "best_rows": R,
            "overhead_pct": overhead,
        })

        f.flush()

        print(
            f"N={N:6d} K={K:6d} | "
            f"Final={final_us:9.3f} us | "
            f"Best={best_us:9.3f} us | "
            f"B={B:3d} V={V} R={R} | "
            f"Overhead={overhead:+.2f}%"
        )

print("\nResults saved to:", OUT)
