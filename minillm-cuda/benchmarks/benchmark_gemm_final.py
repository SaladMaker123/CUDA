import argparse
import csv
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from minillm.extension import (
    gemm_v0,
    gemm_cublas,
    gemm_final,
    gemm_final_config,
    gemm_configs,
)

from benchmarks.cache_control import (
    L2CacheEvictor,
    benchmark,
    probe_cache,
)

from benchmarks.benchmark_gemm import (
    CASES,
    make_inputs,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT / "operators/gemm/inference/results"
)

MODES = [
    "warm_event",
    "warm_graph",
    "cold_event",
]

ROUNDS = 3
ITERATIONS = 30
FLUSH_MIB = 192

QUICK_CASES = [
    (37, 128, 896),
    (37, 896, 896),
    (37, 896, 4864),
    (37, 4864, 896),
    (1024, 4864, 896),
]


def save_csv(path, records):

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(records[0]),
        )

        writer.writeheader()
        writer.writerows(records)


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    rng = random.Random(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    configs = {
        row[0]: row
        for row in gemm_configs()
    }

    cases = QUICK_CASES if args.quick else CASES

    evictor = L2CacheEvictor(FLUSH_MIB)

    probe_cache(evictor)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = "_quick" if args.quick else ""

    summary_path = OUTPUT_DIR / (
        f"gemm_final_all{suffix}.csv"
    )

    raw_path = OUTPUT_DIR / (
        f"gemm_final_raw{suffix}.csv"
    )

    records = []
    raw_records = []

    print("========== GEMM Final Benchmark ==========")
    print("GPU:", torch.cuda.get_device_name())
    print("Shapes:", len(cases))
    print("Modes:", MODES)
    print("Rounds:", ROUNDS)

    for index, (M, N, K) in enumerate(cases):

        X, W = make_inputs(M, N, K)

        cid, split = gemm_final_config(
            M, N, K
        )

        _, BM, BN, BK, TM, TN = configs[cid]

        threads = (
            (BM // TM) *
            (BN // TN) * 32
        )

        smem = (
            4 * (BM + BN) * BK / 1024
        )

        effective_split = min(
            split,
            (K + BK - 1) // BK,
        )

        blocks = (
            ((M + BM - 1) // BM)
            * ((N + BN - 1) // BN)
            * effective_split
        )

        workspace = (
            effective_split * M * N * 4
            if effective_split > 1
            else 0
        )

        tasks = {
            "torch": lambda: F.linear(X, W),
            "cublas": lambda: gemm_cublas(X, W),
            "v0": lambda: gemm_v0(X, W),
            "final": lambda: gemm_final(X, W),
        }

        print(
            f"\n[{index + 1}/{len(cases)}] "
            f"M={M} N={N} K={K} "
            f"Config={cid} Split-K={split}",
            flush=True,
        )

        for mode in MODES:

            samples = {
                name: []
                for name in tasks
            }

            for round_id in range(
                1, ROUNDS + 1
            ):

                order = list(tasks)

                rng.shuffle(order)

                for name in order:

                    us = benchmark(
                        tasks[name],
                        mode,
                        evictor=evictor,
                        iterations=ITERATIONS,
                    )

                    samples[name].append(us)

                    raw_records.append({
                        "M": M,
                        "N": N,
                        "K": K,
                        "mode": mode,
                        "round": round_id,
                        "implementation": name,
                        "us": us,
                    })

            times = {
                name: statistics.median(values)
                for name, values in samples.items()
            }

            torch_us = times["torch"]
            cublas_us = times["cublas"]
            v0_us = times["v0"]
            final_us = times["final"]

            flops = 2.0 * M * N * K

            records.append({
                "M": M,
                "N": N,
                "K": K,
                "mode": mode,
                "config_id": cid,
                "split_k": split,
                "effective_split_k": effective_split,
                "BM": BM,
                "BN": BN,
                "BK": BK,
                "warp_m": TM,
                "warp_n": TN,
                "threads": threads,
                "smem_kib": smem,
                "blocks": blocks,
                "workspace_bytes": workspace,
                "torch_us": torch_us,
                "cublas_us": cublas_us,
                "v0_us": v0_us,
                "final_us": final_us,
                "torch_tflops": flops / (torch_us * 1e6),
                "cublas_tflops": flops / (cublas_us * 1e6),
                "v0_tflops": flops / (v0_us * 1e6),
                "final_tflops": flops / (final_us * 1e6),
                "speedup_vs_torch": torch_us / final_us,
                "speedup_vs_cublas": cublas_us / final_us,
                "speedup_vs_v0": v0_us / final_us,
                "flush_mib": (
                    FLUSH_MIB
                    if mode == "cold_event"
                    else 0
                ),
            })

            print(
                f"{mode:12s} | "
                f"Torch={torch_us:9.3f} us | "
                f"cuBLAS={cublas_us:9.3f} us | "
                f"V0={v0_us:9.3f} us | "
                f"Final={final_us:9.3f} us | "
                f"vs V0={v0_us/final_us:.3f}x | "
                f"vs cuBLAS={cublas_us/final_us:.3f}x",
                flush=True,
            )

        save_csv(summary_path, records)
        save_csv(raw_path, raw_records)

        del tasks, X, W

    assert len(records) == len(cases) * len(MODES)

    assert len(raw_records) == (
        len(records) * ROUNDS * 4
    )

    print("\n========== Benchmark Complete ==========")

    for mode in MODES:

        rows = [
            row for row in records
            if row["mode"] == mode
        ]

        faster_v0 = sum(
            row["speedup_vs_v0"] > 1
            for row in rows
        )

        faster_cublas = sum(
            row["speedup_vs_cublas"] > 1
            for row in rows
        )

        faster_torch = sum(
            row["speedup_vs_torch"] > 1
            for row in rows
        )

        median_v0 = statistics.median(
            row["speedup_vs_v0"]
            for row in rows
        )

        max_v0 = max(
            row["speedup_vs_v0"]
            for row in rows
        )

        median_cublas = statistics.median(
            row["speedup_vs_cublas"]
            for row in rows
        )

        print(f"\nMode: {mode}")

        print(
            f"Faster than V0: "
            f"{faster_v0}/{len(rows)}"
        )

        print(
            f"Faster than cuBLAS: "
            f"{faster_cublas}/{len(rows)}"
        )

        print(
            f"Faster than PyTorch: "
            f"{faster_torch}/{len(rows)}"
        )

        print(
            f"Median speedup vs V0: "
            f"{median_v0:.3f}x"
        )

        print(
            f"Max speedup vs V0: "
            f"{max_v0:.3f}x"
        )

        print(
            f"Median relative cuBLAS performance: "
            f"{median_cublas*100:.2f}%"
        )

    print("\nSummary records:", len(records))
    print("Raw records:", len(raw_records))

    print("Summary:", summary_path)
    print("Raw:", raw_path)

    print("[PASS] Final GEMM benchmark completed")


if __name__ == "__main__":
    main()
