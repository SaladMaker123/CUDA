import argparse
import csv
import random
import statistics
from pathlib import Path

import torch

from minillm.extension import gemm_configs

from benchmarks.cache_control import (
    L2CacheEvictor,
    probe_cache,
)

from benchmarks.benchmark_gemm import (
    CASES,
    QUICK_CASES,
    make_inputs,
)

from benchmarks.tune_gemm import (
    MODES,
    FIELDS,
    search_shape,
    make_record,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT / "operators/gemm/inference/results"
)

TOP5_FILE = (
    OUTPUT_DIR / "gemm_tuning_top5_all.csv"
)

ROUNDS = 3
FLUSH_MIB = 192
ITERATIONS = 30

SHAPE_FIELDS = ("M", "N", "K")


def load_candidates(config_map):

    candidates = {}
    groups = {}

    with TOP5_FILE.open(newline="") as f:

        reader = csv.DictReader(f)

        for row in reader:

            shape = tuple(
                int(row[key])
                for key in SHAPE_FIELDS
            )

            cid = int(row["config_id"])
            rank = int(row["rank"])
            mode = row["mode"]

            assert cid in config_map
            assert mode in MODES
            assert 1 <= rank <= 5

            config = config_map[cid]

            saved_config = [
                int(row[key])
                for key in (
                    "config_id",
                    "BM",
                    "BN",
                    "BK",
                    "warp_m",
                    "warp_n",
                )
            ]

            assert list(config) == saved_config

            candidates.setdefault(
                shape, set()
            ).add(cid)

            groups.setdefault(
                (shape, mode), []
            ).append(rank)

    assert set(candidates) == set(CASES)

    for shape in CASES:
        for mode in MODES:
            assert sorted(
                groups[(shape, mode)]
            ) == [1, 2, 3, 4, 5]

    return {
        shape: [
            config_map[cid]
            for cid in sorted(ids)
        ]
        for shape, ids in candidates.items()
    }


def select_balanced_config(mode_results):

    warm = mode_results["warm_graph"]
    cold = mode_results["cold_event"]

    warm_best = min(warm.values())
    cold_best = min(cold.values())

    assert set(warm) == set(cold)

    scores = {}

    for cid in warm:

        warm_ratio = warm[cid] / warm_best
        cold_ratio = cold[cid] / cold_best

        worst_ratio = max(
            warm_ratio,
            cold_ratio,
        )

        average_ratio = (
            warm_ratio + cold_ratio
        ) / 2

        scores[cid] = (
            worst_ratio,
            average_ratio,
            cid,
        )

    best_id = min(
        scores,
        key=scores.get,
    )

    return {
        "config_id": best_id,
        "warm_best_id": min(
            warm, key=warm.get
        ),
        "cold_best_id": min(
            cold, key=cold.get
        ),
        "warm_us": warm[best_id],
        "cold_us": cold[best_id],
        "warm_best_us": warm_best,
        "cold_best_us": cold_best,
        "warm_penalty_pct": (
            warm[best_id] / warm_best - 1
        ) * 100,
        "cold_penalty_pct": (
            cold[best_id] / cold_best - 1
        ) * 100,
        "max_penalty_pct": (
            scores[best_id][0] - 1
        ) * 100,
    }


def retest_shape(
    X,
    W,
    configs,
    mode,
    evictor,
    rng,
):

    ref_samples = {
        "torch": [],
        "cublas": [],
        "v0": [],
    }

    config_samples = {
        config[0]: []
        for config in configs
    }

    round_records = []

    for round_id in range(1, ROUNDS + 1):

        refs, candidates = search_shape(
            X,
            W,
            configs,
            mode,
            evictor,
            ITERATIONS,
            rng,
        )

        for name, us in refs.items():

            ref_samples[name].append(us)

            round_records.append({
                "round": round_id,
                "implementation": name,
                "config_id": "",
                "us": us,
            })

        for config, us in candidates:

            cid = config[0]

            config_samples[cid].append(us)

            round_records.append({
                "round": round_id,
                "implementation": "tune",
                "config_id": cid,
                "us": us,
            })

    refs = {
        name: statistics.median(samples)
        for name, samples in ref_samples.items()
    }

    times = {
        cid: statistics.median(samples)
        for cid, samples in config_samples.items()
    }

    return refs, times, round_records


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

    torch.backends.cuda.matmul.\
        allow_fp16_reduced_precision_reduction = False

    configs = gemm_configs()

    config_map = {
        config[0]: config
        for config in configs
    }

    assert len(config_map) == 36

    candidate_map = load_candidates(
        config_map
    )

    cases = (
        QUICK_CASES
        if args.quick
        else CASES
    )

    total_candidates = sum(
        len(candidate_map[shape])
        for shape in cases
    )

    total_measurements = (
        total_candidates + len(cases) * 3
    ) * len(MODES) * ROUNDS

    evictor = L2CacheEvictor(FLUSH_MIB)

    probe_cache(evictor)

    suffix = "_quick" if args.quick else ""

    raw_path = OUTPUT_DIR / (
        f"gemm_retest_raw{suffix}.csv"
    )

    summary_path = OUTPUT_DIR / (
        f"gemm_retest_summary{suffix}.csv"
    )

    dispatch_path = OUTPUT_DIR / (
        f"gemm_retest_dispatch{suffix}.csv"
    )

    raw_fields = [
        "M", "N", "K",
        "mode",
        "round",
        "implementation",
        "config_id",
        "us",
    ]

    dispatch_fields = [
        "M", "N", "K",
        "config_id",
        "BM", "BN", "BK",
        "warp_m", "warp_n",
        "warm_best_id",
        "cold_best_id",
        "warm_us",
        "cold_us",
        "warm_best_us",
        "cold_best_us",
        "warm_penalty_pct",
        "cold_penalty_pct",
        "max_penalty_pct",
        "warm_cublas_us",
        "cold_cublas_us",
        "warm_speedup_vs_cublas",
        "cold_speedup_vs_cublas",
        "warm_speedup_vs_v0",
        "cold_speedup_vs_v0",
    ]

    print("========== GEMM Retest ==========")
    print("GPU:", torch.cuda.get_device_name())
    print("Shapes:", len(cases))
    print("Candidate combinations:", total_candidates)
    print("Rounds:", ROUNDS)
    print("Total measurements:", total_measurements)

    with (
        raw_path.open("w", newline="") as raw_file,
        summary_path.open("w", newline="") as summary_file,
        dispatch_path.open("w", newline="") as dispatch_file,
    ):

        raw_writer = csv.DictWriter(
            raw_file,
            fieldnames=raw_fields,
        )

        summary_writer = csv.DictWriter(
            summary_file,
            fieldnames=FIELDS,
        )

        dispatch_writer = csv.DictWriter(
            dispatch_file,
            fieldnames=dispatch_fields,
        )

        raw_writer.writeheader()
        summary_writer.writeheader()
        dispatch_writer.writeheader()

        for index, shape in enumerate(cases):

            M, N, K = shape

            X, W = make_inputs(M, N, K)

            candidates = candidate_map[shape]

            mode_results = {}
            mode_refs = {}

            print(
                f"\n[{index + 1}/{len(cases)}] "
                f"M={M} N={N} K={K} "
                f"Candidates={len(candidates)}",
                flush=True,
            )

            for mode in MODES:

                refs, times, round_records = (
                    retest_shape(
                        X,
                        W,
                        candidates,
                        mode,
                        evictor,
                        rng,
                    )
                )

                mode_results[mode] = times
                mode_refs[mode] = refs

                for record in round_records:

                    raw_writer.writerow({
                        "M": M,
                        "N": N,
                        "K": K,
                        "mode": mode,
                        **record,
                    })

                flush_mib = (
                    FLUSH_MIB
                    if mode == "cold_event"
                    else 0
                )

                for name, us in refs.items():

                    summary_writer.writerow(
                        make_record(
                            mode,
                            M, N, K,
                            name,
                            None,
                            us,
                            refs,
                            flush_mib,
                            "",
                        )
                    )

                ranked = sorted(
                    times.items(),
                    key=lambda item: item[1],
                )

                for rank, (cid, us) in enumerate(
                    ranked, start=1
                ):

                    summary_writer.writerow(
                        make_record(
                            mode,
                            M, N, K,
                            "tune",
                            config_map[cid],
                            us,
                            refs,
                            flush_mib,
                            rank,
                        )
                    )

                best_id, best_us = ranked[0]

                print(
                    f"{mode:12s} "
                    f"Best={best_id:2d} "
                    f"Time={best_us:.3f} us "
                    f"vs BLAS="
                    f"{refs['cublas']/best_us:.3f}x",
                    flush=True,
                )

            selected = select_balanced_config(
                mode_results
            )

            cid = selected["config_id"]

            _, BM, BN, BK, TM, TN = (
                config_map[cid]
            )

            warm_refs = mode_refs["warm_graph"]
            cold_refs = mode_refs["cold_event"]

            dispatch_writer.writerow({
                "M": M,
                "N": N,
                "K": K,
                "BM": BM,
                "BN": BN,
                "BK": BK,
                "warp_m": TM,
                "warp_n": TN,
                **selected,
                "warm_cublas_us": warm_refs["cublas"],
                "cold_cublas_us": cold_refs["cublas"],
                "warm_speedup_vs_cublas": (
                    warm_refs["cublas"]
                    / selected["warm_us"]
                ),
                "cold_speedup_vs_cublas": (
                    cold_refs["cublas"]
                    / selected["cold_us"]
                ),
                "warm_speedup_vs_v0": (
                    warm_refs["v0"]
                    / selected["warm_us"]
                ),
                "cold_speedup_vs_v0": (
                    cold_refs["v0"]
                    / selected["cold_us"]
                ),
            })

            print(
                f"Selected Config={cid} | "
                f"Block={BM}x{BN}x{BK} | "
                f"Warp={TM}x{TN}"
            )

            print(
                f"Warm penalty="
                f"{selected['warm_penalty_pct']:.2f}% | "
                f"Cold penalty="
                f"{selected['cold_penalty_pct']:.2f}%",
                flush=True,
            )

            raw_file.flush()
            summary_file.flush()
            dispatch_file.flush()

            del X, W

    print("\n========== Retest Complete ==========")
    print("Raw:", raw_path)
    print("Summary:", summary_path)
    print("Dispatch:", dispatch_path)
    print("[PASS] GEMM candidate retest completed")


if __name__ == "__main__":
    main()
