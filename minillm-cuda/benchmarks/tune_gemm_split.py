import argparse
import csv
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from minillm.extension import (
    gemm_tune,
    gemm_split_tune,
    gemm_cublas,
    gemm_configs,
)

from benchmarks.cache_control import (
    L2CacheEvictor,
    benchmark,
    probe_cache,
)

from benchmarks.benchmark_gemm import make_inputs


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "operators/gemm/inference/results"

CONFIGS = [27, 28, 30]
SPLITS = [1, 2, 4, 8, 16]
MODES = ["warm_graph", "cold_event"]

ROUNDS = 3
ITERATIONS = 30
FLUSH_MIB = 192

CASES = [
    (M, N, K)
    for M in [16, 37, 64, 128]
    for N, K in [
        (128, 896),
        (896, 896),
        (896, 4864),
    ]
]


def save_csv(path, records):

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)


def load_baselines():

    path = OUTPUT_DIR / "gemm_retest_dispatch.csv"

    with path.open(newline="") as f:

        return {
            (
                int(row["M"]),
                int(row["N"]),
                int(row["K"]),
            ): int(row["config_id"])
            for row in csv.DictReader(f)
        }


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    rng = random.Random(42)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    config_map = {
        row[0]: row for row in gemm_configs()
    }

    baseline_map = load_baselines()

    cases = (
        [(37, 128, 896), (37, 896, 4864)]
        if args.quick else CASES
    )

    evictor = L2CacheEvictor(FLUSH_MIB)
    probe_cache(evictor)

    suffix = "_quick" if args.quick else ""

    raw_path = OUTPUT_DIR / f"gemm_split_raw{suffix}.csv"
    summary_path = OUTPUT_DIR / f"gemm_split_summary{suffix}.csv"
    dispatch_path = OUTPUT_DIR / f"gemm_split_dispatch{suffix}.csv"

    raw = []
    summary = []
    dispatch = []

    for index, shape in enumerate(cases):

        M, N, K = shape

        X, W = make_inputs(M, N, K)

        baseline_id = baseline_map[shape]
        baseline_key = ("custom", baseline_id, 1)

        shape_info = {"M": M, "N": N, "K": K}

        tasks = {
            ("torch", -1, 0): lambda: F.linear(X, W),
            ("cublas", -1, 0): lambda: gemm_cublas(X, W),
        }

        candidates = {
            (cid, split)
            for cid in CONFIGS
            for split in SPLITS
        }

        candidates.add((baseline_id, 1))

        for cid, split in sorted(candidates):

            if split == 1:

                fn = lambda cid=cid: gemm_tune(
                    X, W, cid
                )

            else:

                fn = lambda cid=cid, split=split: (
                    gemm_split_tune(X, W, cid, split)
                )

            tasks[("custom", cid, split)] = fn

        results = {}

        print(
            f"\n[{index + 1}/{len(cases)}] "
            f"M={M} N={N} K={K}",
            flush=True,
        )

        for mode in MODES:

            samples = {key: [] for key in tasks}

            for round_id in range(1, ROUNDS + 1):

                order = list(tasks)
                rng.shuffle(order)

                for key in order:

                    name, cid, split = key

                    us = benchmark(
                        tasks[key],
                        mode,
                        evictor=evictor,
                        iterations=ITERATIONS,
                    )

                    samples[key].append(us)

                    raw.append({
                        **shape_info,
                        "mode": mode,
                        "round": round_id,
                        "implementation": name,
                        "config_id": cid,
                        "split_k": split,
                        "us": us,
                    })

                print(
                    f"{mode}: "
                    f"round {round_id}/{ROUNDS} complete",
                    flush=True,
                )

            times = {
                key: statistics.median(values)
                for key, values in samples.items()
            }

            results[mode] = times

            baseline_us = times[baseline_key]
            cublas_us = times[("cublas", -1, 0)]
            torch_us = times[("torch", -1, 0)]

            ranked = sorted(
                (key for key in times if key[0] == "custom"),
                key=times.get,
            )

            ranks = {
                key: rank
                for rank, key in enumerate(ranked, 1)
            }

            for key, us in times.items():

                name, cid, split = key

                if name == "custom":

                    _, BM, BN, BK, TM, TN = config_map[cid]

                    effective_split = min(
                        split, (K + BK - 1) // BK
                    )

                    blocks = (
                        ((M + BM - 1) // BM)
                        * ((N + BN - 1) // BN)
                        * effective_split
                    )

                    workspace = (
                        effective_split * M * N * 4
                        if effective_split > 1 else 0
                    )

                else:

                    BM = BN = BK = TM = TN = ""
                    blocks = workspace = ""

                summary.append({
                    **shape_info,
                    "mode": mode,
                    "implementation": name,
                    "config_id": cid,
                    "split_k": split,
                    "BM": BM,
                    "BN": BN,
                    "BK": BK,
                    "warp_m": TM,
                    "warp_n": TN,
                    "blocks": blocks,
                    "workspace_bytes": workspace,
                    "us": us,
                    "tflops": 2.0 * M * N * K / (us * 1e6),
                    "baseline_us": baseline_us,
                    "cublas_us": cublas_us,
                    "torch_us": torch_us,
                    "speedup_vs_baseline": baseline_us / us,
                    "speedup_vs_cublas": cublas_us / us,
                    "speedup_vs_torch": torch_us / us,
                    "rank": ranks.get(key, ""),
                })

            print(
                f"\n{mode}: "
                f"Baseline={baseline_us:.3f} us | "
                f"cuBLAS={cublas_us:.3f} us"
            )

            for rank, key in enumerate(ranked[:5], 1):

                _, cid, split = key
                us = times[key]

                print(
                    f"Top {rank}: Config={cid:2d} "
                    f"Split-K={split:2d} "
                    f"Time={us:.3f} us "
                    f"vs Baseline={baseline_us/us:.3f}x "
                    f"vs cuBLAS={cublas_us/us:.3f}x"
                )

        warm = results["warm_graph"]
        cold = results["cold_event"]

        keys = [
            key for key in warm
            if key[0] == "custom"
        ]

        warm_best = min(warm[key] for key in keys)
        cold_best = min(cold[key] for key in keys)

        def score(key):

            rw = warm[key] / warm_best
            rc = cold[key] / cold_best

            return (
                max(rw, rc),
                (rw + rc) / 2,
                key[2],
                key[1],
            )

        selected = min(keys, key=score)

        _, cid, split = selected
        _, BM, BN, BK, TM, TN = config_map[cid]

        wu = warm[selected]
        cu = cold[selected]

        wb = warm[baseline_key]
        cb = cold[baseline_key]

        wc = warm[("cublas", -1, 0)]
        cc = cold[("cublas", -1, 0)]

        dispatch.append({
            **shape_info,
            "baseline_config": baseline_id,
            "selected_config": cid,
            "split_k": split,
            "BM": BM,
            "BN": BN,
            "BK": BK,
            "warp_m": TM,
            "warp_n": TN,
            "warm_us": wu,
            "cold_us": cu,
            "warm_baseline_us": wb,
            "cold_baseline_us": cb,
            "warm_cublas_us": wc,
            "cold_cublas_us": cc,
            "warm_speedup_vs_baseline": wb / wu,
            "cold_speedup_vs_baseline": cb / cu,
            "warm_speedup_vs_cublas": wc / wu,
            "cold_speedup_vs_cublas": cc / cu,
            "warm_penalty_pct": (wu / warm_best - 1) * 100,
            "cold_penalty_pct": (cu / cold_best - 1) * 100,
        })

        print(
            f"\nSelected: Config={cid}, Split-K={split}"
        )

        print(
            f"Warm: {wu:.3f} us | Speedup={wb/wu:.3f}x"
        )

        print(
            f"Cold: {cu:.3f} us | Speedup={cb/cu:.3f}x",
            flush=True,
        )

        save_csv(raw_path, raw)
        save_csv(summary_path, summary)
        save_csv(dispatch_path, dispatch)

        del tasks, X, W

    assert len(dispatch) == len(cases)
    assert len(raw) == len(summary) * ROUNDS

    print("\n========== Search Complete ==========")
    print("Raw records:", len(raw))
    print("Summary records:", len(summary))
    print("Dispatch records:", len(dispatch))

    print("Raw:", raw_path)
    print("Summary:", summary_path)
    print("Dispatch:", dispatch_path)

    print("[PASS] Split-K parameter search completed")


if __name__ == "__main__":
    main()
