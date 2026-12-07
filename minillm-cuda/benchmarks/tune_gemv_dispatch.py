import csv
import random
import statistics
from pathlib import Path

import torch
from minillm.extension import gemv_final, gemv_tune

torch.manual_seed(42)
random.seed(42)

# Region A: small N, large K
SHAPES_A = [
    (N, K)
    for N in (64, 128, 129, 192, 256, 384, 512)
    for K in (8192, 16384)
]

SHAPES_A += [
    (N, K)
    for N in (128, 256)
    for K in (4096, 6144, 8184)
]

CONFIGS_A = [
    (128, 1, 0),
    (256, 1, 0),
    (512, 1, 0),
    (64, 8, 1),
    (128, 8, 1),
    (256, 8, 1),
    (512, 8, 1),
    (128, 8, 2),
]

# Region B: medium N, K around 1024
SHAPES_B = [
    (N, 1024)
    for N in (
        1024, 1536, 2048, 2049,
        2560, 3072, 4096, 4864
    )
]

SHAPES_B += [
    (N, K)
    for N in (2048, 4096)
    for K in (896, 1152)
]

CONFIGS_B = [
    (64, 8, 1),
    (128, 8, 1),
    (256, 8, 1),
    (512, 8, 1),
    (64, 4, 1),
    (128, 4, 1),
    (64, 2, 2),
    (128, 2, 2),
    (256, 2, 2),
    (128, 8, 2),
    (256, 8, 2),
]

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

    return statistics.median(times), min(times), max(times)


FIELDS = [
    "region", "N", "K", "impl",
    "block_size", "vec", "rows_per_warp",
    "median_us", "min_us", "max_us",
]

SUMMARY_FIELDS = [
    "region", "N", "K",
    "final_us", "best_us",
    "best_block", "best_vec", "best_rows",
    "overhead_pct",
]

with (
    (OUT / "dispatch_scan_all.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f,
    (OUT / "dispatch_scan_best.csv").open(
        "w", newline="", encoding="utf-8"
    ) as g
):
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    summary = csv.DictWriter(g, fieldnames=SUMMARY_FIELDS)

    writer.writeheader()
    summary.writeheader()

    count = 0

    for region, shapes, configs in (
        ("A", SHAPES_A, CONFIGS_A),
        ("B", SHAPES_B, CONFIGS_B),
    ):
        for N, K in shapes:
            W = torch.randn(
                N, K, device="cuda", dtype=torch.float16
            )
            X = torch.randn(
                K, device="cuda", dtype=torch.float16
            )

            torch.cuda.synchronize()

            tasks = [
                ("final", 0, 0, 0,
                 lambda: gemv_final(W, X))
            ]

            for B, V, R in configs:
                if (
                    K % V != 0
                    or W.data_ptr() % (V * 2) != 0
                    or X.data_ptr() % (V * 2) != 0
                ):
                    continue

                tasks.append((
                    "tune", B, V, R,
                    lambda B=B, V=V, R=R:
                        gemv_tune(W, X, B, V, R)
                ))

            random.shuffle(tasks)

            results = []

            for name, B, V, R, fn in tasks:
                us, lo, hi = benchmark(fn)

                result = {
                    "region": region,
                    "N": N,
                    "K": K,
                    "impl": name,
                    "block_size": B,
                    "vec": V,
                    "rows_per_warp": R,
                    "median_us": us,
                    "min_us": lo,
                    "max_us": hi,
                }

                writer.writerow(result)
                results.append(result)
                count += 1

            final = next(
                r for r in results if r["impl"] == "final"
            )

            best = min(
                (r for r in results if r["impl"] == "tune"),
                key=lambda r: r["median_us"]
            )

            final_us = final["median_us"]
            best_us = best["median_us"]

            B = best["block_size"]
            V = best["vec"]
            R = best["rows_per_warp"]

            overhead = (final_us / best_us - 1) * 100

            summary.writerow({
                "region": region,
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
            g.flush()

            print(
                f"[{region}] "
                f"N={N:5d} K={K:5d} | "
                f"Final={final_us:.3f} us | "
                f"Best={best_us:.3f} us | "
                f"B={B:3d} V={V} R={R} | "
                f"Overhead={overhead:+.2f}%"
            )

            del tasks, W, X

print("\nTotal benchmark records:", count)
print("Results saved to:", OUT)
