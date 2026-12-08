import argparse
import csv
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from minillm.extension import (
    gemm_v0,
    gemm_cublas,
    gemm_tune,
    gemm_configs,
)

from benchmarks.cache_control import (
    L2CacheEvictor,
    benchmark,
    probe_cache,
)

from benchmarks.benchmark_gemm import (
    CASES,
    QUICK_CASES,
    make_inputs,
    calculate_tflops,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT / "operators/gemm/inference/results"
)

MODES = (
    "warm_graph",
    "cold_event",
)

FIELDS = [
    "mode",
    "M",
    "N",
    "K",
    "implementation",
    "config_id",
    "BM",
    "BN",
    "BK",
    "warp_m",
    "warp_n",
    "threads",
    "smem_kib",
    "blocks",
    "us",
    "tflops",
    "torch_us",
    "cublas_us",
    "v0_us",
    "speedup_vs_torch",
    "speedup_vs_cublas",
    "speedup_vs_v0",
    "flush_mib",
    "rank",
]


def make_record(
    mode,
    M, N, K,
    name,
    config,
    us,
    refs,
    flush_mib,
    rank,
):

    if config is not None:

        cid, BM, BN, BK, TM, TN = config

        threads = (
            (BM // TM) *
            (BN // TN) * 32
        )

        smem = (
            4 * (BM + BN) * BK / 1024
        )

        blocks = (
            ((M + BM - 1) // BM) *
            ((N + BN - 1) // BN)
        )

    else:

        cid = BM = BN = BK = ""
        TM = TN = threads = smem = ""
        blocks = ""

    return {
        "mode": mode,
        "M": M,
        "N": N,
        "K": K,
        "implementation": name,
        "config_id": cid,
        "BM": BM,
        "BN": BN,
        "BK": BK,
        "warp_m": TM,
        "warp_n": TN,
        "threads": threads,
        "smem_kib": smem,
        "blocks": blocks,
        "us": us,
        "tflops": calculate_tflops(
            M, N, K, us
        ),
        "torch_us": refs["torch"],
        "cublas_us": refs["cublas"],
        "v0_us": refs["v0"],
        "speedup_vs_torch": (
            refs["torch"] / us
        ),
        "speedup_vs_cublas": (
            refs["cublas"] / us
        ),
        "speedup_vs_v0": (
            refs["v0"] / us
        ),
        "flush_mib": flush_mib,
        "rank": rank,
    }


def search_shape(
    X,
    W,
    configs,
    mode,
    evictor,
    iterations,
    rng,
):

    tasks = [
        ("torch", None, lambda: F.linear(X, W)),
        ("cublas", None, lambda: gemm_cublas(X, W)),
        ("v0", None, lambda: gemm_v0(X, W)),
    ]

    for config in configs:

        cid = config[0]

        tasks.append((
            "tune",
            config,
            lambda cid=cid: gemm_tune(X, W, cid),
        ))

    # Randomize measurement order
    rng.shuffle(tasks)

    references = {}
    candidates = []

    for name, config, fn in tasks:

        us = benchmark(
            fn,
            mode,
            evictor=evictor,
            iterations=iterations,
        )

        if name == "tune":
            candidates.append((config, us))
        else:
            references[name] = us

    # Lower latency is better
    candidates.sort(key=lambda item: item[1])

    return references, candidates


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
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

    args = parser.parse_args()

    if args.iterations <= 0:
        parser.error("iterations must be positive")

    if args.flush_mib <= 0:
        parser.error("flush-mib must be positive")

    torch.manual_seed(42)

    rng = random.Random(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cuda.matmul.\
        allow_fp16_reduced_precision_reduction = False

    configs = gemm_configs()

    assert len(configs) == 36

    assert len({
        config[0] for config in configs
    }) == len(configs)

    cases = (
        QUICK_CASES
        if args.quick
        else CASES
    )

    modes = (
        MODES
        if args.mode == "all"
        else [args.mode]
    )

    evictor = None

    if "cold_event" in modes:

        evictor = L2CacheEvictor(
            args.flush_mib
        )

        probe_cache(evictor)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = "_quick" if args.quick else ""

    all_path = OUTPUT_DIR / (
        f"gemm_tuning_{args.mode}{suffix}.csv"
    )

    top_path = OUTPUT_DIR / (
        f"gemm_tuning_top5_{args.mode}{suffix}.csv"
    )

    total = (
        len(cases)
        * len(modes)
        * (len(configs) + 3)
    )

    print("========== GEMM Parameter Search ==========")
    print("GPU:", torch.cuda.get_device_name())
    print("Configurations:", len(configs))
    print("Shapes:", len(cases))
    print("Modes:", ", ".join(modes))
    print("Total measurements:", total)

    with (
        all_path.open("w", newline="") as all_file,
        top_path.open("w", newline="") as top_file,
    ):

        all_writer = csv.DictWriter(
            all_file,
            fieldnames=FIELDS,
        )

        top_writer = csv.DictWriter(
            top_file,
            fieldnames=FIELDS,
        )

        all_writer.writeheader()
        top_writer.writeheader()

        for index, (M, N, K) in enumerate(cases):

            X, W = make_inputs(M, N, K)

            print(
                f"\n[{index + 1}/{len(cases)}] "
                f"M={M} N={N} K={K}",
                flush=True,
            )

            for mode in modes:

                refs, candidates = search_shape(
                    X,
                    W,
                    configs,
                    mode,
                    evictor,
                    args.iterations,
                    rng,
                )

                flush_mib = (
                    args.flush_mib
                    if mode == "cold_event"
                    else 0
                )

                for name, us in refs.items():

                    record = make_record(
                        mode,
                        M, N, K,
                        name,
                        None,
                        us,
                        refs,
                        flush_mib,
                        "",
                    )

                    all_writer.writerow(record)

                print(f"\nMode: {mode}")

                print(
                    f"Torch: {refs['torch']:.3f} us | "
                    f"cuBLAS: {refs['cublas']:.3f} us | "
                    f"V0: {refs['v0']:.3f} us"
                )

                for rank, (config, us) in enumerate(
                    candidates, start=1
                ):

                    record = make_record(
                        mode,
                        M, N, K,
                        "tune",
                        config,
                        us,
                        refs,
                        flush_mib,
                        rank,
                    )

                    all_writer.writerow(record)

                    if rank <= 5:

                        top_writer.writerow(record)

                        cid, BM, BN, BK, TM, TN = config

                        print(
                            f"Top {rank}: "
                            f"Config={cid:2d} "
                            f"Block={BM}x{BN}x{BK} "
                            f"Warp={TM}x{TN} "
                            f"Time={us:.3f} us "
                            f"vs V0={refs['v0']/us:.3f}x "
                            f"vs BLAS={refs['cublas']/us:.3f}x",
                            flush=True,
                        )

                all_file.flush()
                top_file.flush()

            del X, W

    print("\n========== Search Complete ==========")
    print("All results:", all_path)
    print("Top 5:", top_path)
    print("[PASS] GEMM parameter search completed")


if __name__ == "__main__":
    main()
