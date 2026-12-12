import argparse
import csv
import math
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
import flashinfer

from torch.nn.attention import (
    SDPBackend,
    sdpa_kernel,
)

from minillm import extension

from benchmarks.cache_control import (
    L2CacheEvictor,
    benchmark,
    benchmark_graph,
    probe_cache,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT / "operators/prefill_attention/results"
)

B = 1
H_Q = 14
H_KV = 2
D = 64

GROUP_SIZE = H_Q // H_KV
SCALE = 1.0 / math.sqrt(D)
CAUSAL = True

SEQUENCE_LENGTHS = [
    16,
    37,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
]

QUICK_LENGTHS = [
    37,
    512,
    4096,
]

MODES = [
    "warm_event",
    "warm_graph",
    "cold_event",
]

ROUNDS = 3
ITERATIONS = 30
GRAPH_SAMPLES = 30
FLUSH_MIB = 192

ATOL = 3e-3
RTOL = 3e-3

MIB = 1024 * 1024


def save_csv(path, records):

    if not records:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(records[0]),
        )

        writer.writeheader()
        writer.writerows(records)


def make_inputs(S):

    Q = torch.randn(
        B, H_Q, S, D,
        device="cuda",
        dtype=torch.float16,
    )

    K = torch.randn(
        B, H_KV, S, D,
        device="cuda",
        dtype=torch.float16,
    )

    V = torch.randn(
        B, H_KV, S, D,
        device="cuda",
        dtype=torch.float16,
    )

    return Q, K, V


def select_graph_ops(S):

    if S <= 512:
        return 16

    if S <= 1024:
        return 8

    if S <= 2048:
        return 4

    return 1


def reference_attention(Q, K, V):

    S = Q.size(2)

    Q32 = Q.float()

    K32 = K.float().repeat_interleave(
        GROUP_SIZE,
        dim=1,
    )

    V32 = V.float().repeat_interleave(
        GROUP_SIZE,
        dim=1,
    )

    KT = K32.transpose(-1, -2)

    O = torch.empty_like(
        Q,
        dtype=torch.float32,
    )

    key_positions = torch.arange(
        S,
        device=Q.device,
    )

    chunk_size = 256

    for start in range(0, S, chunk_size):

        end = min(start + chunk_size, S)

        scores = torch.matmul(
            Q32[:, :, start:end, :],
            KT,
        ) * SCALE

        if CAUSAL:

            query_positions = torch.arange(
                start,
                end,
                device=Q.device,
            )

            mask = (
                key_positions[None, :]
                > query_positions[:, None]
            )

            scores.masked_fill_(
                mask,
                float("-inf"),
            )

        probabilities = torch.softmax(
            scores,
            dim=-1,
        )

        O[:, :, start:end, :] = (
            torch.matmul(
                probabilities,
                V32,
            )
        )

    return O


def pytorch_attention(Q, K, V):

    O = F.scaled_dot_product_attention(
        Q,
        K,
        V,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=CAUSAL,
        scale=SCALE,
        enable_gqa=True,
    )

    return O.contiguous()


def flashinfer_attention(Q, K, V):

    if Q.size(0) != 1:
        raise ValueError(
            "FlashInfer single prefill requires B=1"
        )

    # BHSD -> NHD
    q = Q[0].transpose(
        0, 1
    ).contiguous()

    # BHSD -> HND
    k = K[0]
    v = V[0]

    o = flashinfer.single_prefill_with_kv_cache(
        q,
        k,
        v,
        causal=CAUSAL,
        kv_layout="HND",
        pos_encoding_mode="NONE",
        use_fp16_qk_reduction=False,
        sm_scale=SCALE,
        backend="fa2",
        return_lse=False,
    )

    # NHD -> BHSD
    O = o.transpose(
        0, 1
    ).unsqueeze(0).contiguous()

    return O


def build_tasks(Q, K, V, versions, with_baselines=False):

    tasks = {}
    backends = {}

    for version in versions:

        fn = getattr(
            extension,
            f"prefill_attention_{version}",
        )

        tasks[version] = (
            lambda fn=fn: fn(
                Q, K, V, CAUSAL
            )
        )

        backends[version] = (
            "cuBLAS Strided Batched GEMM + Softmax Final"
            if version == "v0"
            else f"MiniLLM CUDA {version}"
        )

    if with_baselines:
        tasks["torch_flash"] = (
            lambda: pytorch_attention(Q, K, V)
        )

        tasks["flashinfer_fa2"] = (
            lambda: flashinfer_attention(Q, K, V)
        )

        backends["torch_flash"] = (
            "FLASH_ATTENTION"
        )

        backends["flashinfer_fa2"] = (
            "fa2"
        )

    return tasks, backends


def check_correctness(fn, reference, Q):

    try:

        O = fn()

        torch.cuda.synchronize()

    except Exception as error:

        return {
            "status": "BACKEND_ERROR",
            "max_abs_error": "",
            "reason": str(error),
        }

    max_abs_error = ""

    try:

        assert O.shape == Q.shape, (
            f"Unexpected shape: {O.shape}"
        )

        assert O.dtype == torch.float16, (
            f"Unexpected dtype: {O.dtype}"
        )

        assert O.device == Q.device

        assert O.is_contiguous(), (
            "Output is not contiguous"
        )

        assert torch.isfinite(O).all().item(), (
            "Output contains NaN or Inf"
        )

        max_abs_error = (
            O.float() - reference
        ).abs().max().item()

        torch.testing.assert_close(
            O.float(),
            reference,
            atol=ATOL,
            rtol=RTOL,
        )

        return {
            "status": "PASS",
            "max_abs_error": max_abs_error,
            "reason": "",
        }

    except Exception as error:

        return {
            "status": "CORRECTNESS_FAIL",
            "max_abs_error": max_abs_error,
            "reason": str(error),
        }


def run_benchmark(
    fn,
    mode,
    evictor,
    graph_ops,
):

    if mode == "warm_graph":

        return benchmark_graph(
            fn,
            warmup=10,
            graph_ops=graph_ops,
            samples=GRAPH_SAMPLES,
        )

    return benchmark(
        fn,
        mode,
        evictor=evictor,
        iterations=ITERATIONS,
    )


def make_metadata(
    S,
    mode,
    graph_ops,
    gpu_name,
    compute_capability,
):

    workspace_bytes = (
        4 * B * H_Q * S * S
    )

    return {
        "gpu": gpu_name,
        "compute_capability": compute_capability,
        "torch_version": str(torch.__version__),
        "flashinfer_version": str(
            flashinfer.__version__
        ),
        "B": B,
        "H_Q": H_Q,
        "H_KV": H_KV,
        "D": D,
        "S": S,
        "group_size": GROUP_SIZE,
        "dtype": "fp16",
        "causal": CAUSAL,
        "layout": "BHSD",
        "mode": mode,
        "rounds": ROUNDS,
        "event_iterations": (
            ITERATIONS
            if mode != "warm_graph"
            else 0
        ),
        "graph_ops": (
            graph_ops
            if mode == "warm_graph"
            else 0
        ),
        "graph_samples": (
            GRAPH_SAMPLES
            if mode == "warm_graph"
            else 0
        ),
        "flush_mib": (
            FLUSH_MIB
            if mode == "cold_event"
            else 0
        ),
        "v0_ap_bytes": workspace_bytes,
        "v0_ap_mib": workspace_bytes / MIB,
    }


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    parser.add_argument(
        "--versions",
        nargs="+",
        default=["v0"],
    )

    parser.add_argument(
        "--with-baselines",
        action="store_true",
    )

    args = parser.parse_args()

    versions = list(
        dict.fromkeys(
            args.versions
        )
    )

    torch.manual_seed(42)

    rng = random.Random(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    gpu_name = torch.cuda.get_device_name()

    major, minor = (
        torch.cuda.get_device_capability()
    )

    compute_capability = f"{major}.{minor}"

    lengths = (
        QUICK_LENGTHS
        if args.quick
        else SEQUENCE_LENGTHS
    )

    version_tag = "_".join(versions)

    result_dir = OUTPUT_DIR / version_tag

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = (
        "_quick"
        if args.quick
        else ""
    )

    summary_path = result_dir / (
        f"prefill_attention_{version_tag}"
        f"_summary{suffix}.csv"
    )

    raw_path = result_dir / (
        f"prefill_attention_{version_tag}"
        f"_raw{suffix}.csv"
    )

    correctness_path = result_dir / (
        f"prefill_attention_{version_tag}"
        f"_correctness{suffix}.csv"
    )

    records = []
    raw_records = []
    correctness_records = []

    print(
        "========== Prefill Attention Benchmark =========="
    )

    print("GPU:", gpu_name)
    print("Compute Capability:", compute_capability)
    print("PyTorch:", torch.__version__)
    print("FlashInfer:", flashinfer.__version__)
    print("Versions:", versions)
    print("Sequence Lengths:", lengths)
    print("Modes:", MODES)
    print("Rounds:", ROUNDS)
    print("Event Iterations:", ITERATIONS)
    print("Graph Samples:", GRAPH_SAMPLES)
    print("GQA Group Size:", GROUP_SIZE)
    print("Causal:", CAUSAL)
    print("Layout: BHSD")
    print("Output Dtype: FP16")

    evictor = L2CacheEvictor(FLUSH_MIB)

    probe_cache(evictor)

    # Only allow PyTorch FlashAttention.
    # No Math / Efficient / cuDNN fallback.
    with sdpa_kernel(
        SDPBackend.FLASH_ATTENTION
    ):

        for index, S in enumerate(lengths):

            Q, K, V = make_inputs(S)

            graph_ops = select_graph_ops(S)

            tasks, backends = build_tasks(
                Q, K, V, versions,
                args.with_baselines
            )

            workspace_mib = (
                4 * B * H_Q * S * S / MIB
            )

            print(
                f"\n[{index + 1}/{len(lengths)}] "
                f"B={B} H_Q={H_Q} H_KV={H_KV} "
                f"S={S} D={D}",
                flush=True,
            )

            print(
                f"V0 A+P: {workspace_mib:.3f} MiB | "
                f"Graph Ops: {graph_ops}",
                flush=True,
            )

            # Independent FP32 reference.
            # Outside all timing regions.
            reference = reference_attention(
                Q, K, V
            )

            checks = {}

            print("Correctness:")

            for name, fn in tasks.items():

                result = check_correctness(
                    fn,
                    reference,
                    Q,
                )

                checks[name] = result

                correctness_records.append({
                    "B": B,
                    "H_Q": H_Q,
                    "H_KV": H_KV,
                    "S": S,
                    "D": D,
                    "implementation": name,
                    "backend": backends[name],
                    "atol": ATOL,
                    "rtol": RTOL,
                    **result,
                })

                if result["status"] == "PASS":

                    print(
                        f"  {name:18s} PASS | "
                        f"Max Error="
                        f"{result['max_abs_error']:.6e}",
                        flush=True,
                    )

                else:

                    print(
                        f"  {name:18s} "
                        f"{result['status']}",
                        flush=True,
                    )

                    print(
                        result["reason"],
                        flush=True,
                    )

                    # Stop if CUDA is in a fatal state.
                    torch.cuda.synchronize()

            save_csv(
                correctness_path,
                correctness_records,
            )

            del reference

            torch.cuda.synchronize()
            torch.cuda.empty_cache()

            # Benchmark only implementations that
            # passed correctness.
            valid_tasks = {
                name: fn
                for name, fn in tasks.items()
                if checks[name]["status"] == "PASS"
            }

            for mode in MODES:

                metadata = make_metadata(
                    S,
                    mode,
                    graph_ops,
                    gpu_name,
                    compute_capability,
                )

                samples = {
                    name: []
                    for name in valid_tasks
                }

                errors = {}

                for round_id in range(
                    1, ROUNDS + 1
                ):

                    order = list(valid_tasks)

                    rng.shuffle(order)

                    for name in order:

                        if name in errors:
                            continue

                        try:

                            if mode == "warm_graph":

                                torch.cuda.empty_cache()

                            us = run_benchmark(
                                valid_tasks[name],
                                mode,
                                evictor,
                                graph_ops,
                            )

                            if (
                                not math.isfinite(us)
                                or us <= 0
                            ):

                                raise RuntimeError(
                                    f"Invalid latency: {us}"
                                )

                            samples[name].append(us)

                            raw_records.append({
                                **metadata,
                                "round": round_id,
                                "implementation": name,
                                "backend": backends[name],
                                "us": us,
                                "status": "PASS",
                                "reason": "",
                            })

                            print(
                                f"  {mode:12s} | "
                                f"Round {round_id}/{ROUNDS} | "
                                f"{name:18s} | "
                                f"{us:10.3f} us",
                                flush=True,
                            )

                        except Exception as error:

                            errors[name] = str(error)

                            raw_records.append({
                                **metadata,
                                "round": round_id,
                                "implementation": name,
                                "backend": backends[name],
                                "us": "",
                                "status": "BENCHMARK_ERROR",
                                "reason": str(error),
                            })

                            save_csv(
                                raw_path,
                                raw_records,
                            )

                            print(
                                f"[ERROR] S={S} "
                                f"{mode} {name}: {error}",
                                flush=True,
                            )

                            # Do not silently continue
                            # after a fatal CUDA error.
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()

                times = {
                    name: statistics.median(values)
                    for name, values in samples.items()
                    if (
                        len(values) == ROUNDS
                        and name not in errors
                    )
                }

                v0_us = times.get("v0")

                print(
                    f"\n  Summary: {mode}",
                    flush=True,
                )

                for name in tasks:

                    status = checks[name]["status"]

                    reason = checks[name]["reason"]

                    if name in errors:

                        status = "BENCHMARK_ERROR"
                        reason = errors[name]

                    us = times.get(name)

                    speedup = (
                        v0_us / us
                        if (
                            v0_us is not None
                            and us is not None
                        )
                        else ""
                    )

                    records.append({
                        **metadata,
                        "implementation": name,
                        "backend": backends[name],
                        "completed_rounds": len(
                            samples.get(name, [])
                        ),
                        "median_us": (
                            us if us is not None else ""
                        ),
                        "speedup_vs_v0": speedup,
                        "max_abs_error": (
                            checks[name]["max_abs_error"]
                        ),
                        "status": status,
                        "reason": reason,
                    })

                    if us is not None:

                        speedup_text = (
                            f"{speedup:.3f}x"
                            if speedup != ""
                            else "N/A"
                        )

                        print(
                            f"    {name:18s} "
                            f"{us:10.3f} us | "
                            f"vs V0={speedup_text}",
                            flush=True,
                        )

                    else:

                        print(
                            f"    {name:18s} "
                            f"{status}",
                            flush=True,
                        )

                save_csv(
                    summary_path,
                    records,
                )

                save_csv(
                    raw_path,
                    raw_records,
                )

            del tasks
            del valid_tasks
            del fn
            del Q, K, V

            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    expected_summary = (
        len(lengths)
        * len(MODES)
        * (len(versions) + (2 if args.with_baselines else 0))
    )

    expected_raw = (
        expected_summary * ROUNDS
    )

    expected_correctness = (
        len(lengths)
        * (len(versions) + (2 if args.with_baselines else 0))
    )

    passed_summary = sum(
        row["status"] == "PASS"
        for row in records
    )

    passed_correctness = sum(
        row["status"] == "PASS"
        for row in correctness_records
    )

    print(
        "\n========== Benchmark Complete =========="
    )

    print(
        f"Correctness: "
        f"{passed_correctness}/{expected_correctness}"
    )

    print(
        f"Benchmark: "
        f"{passed_summary}/{expected_summary}"
    )

    print(
        f"Summary Records: "
        f"{len(records)}/{expected_summary}"
    )

    print(
        f"Raw Records: "
        f"{len(raw_records)}/{expected_raw}"
    )

    print("\nSummary:", summary_path)
    print("Raw:", raw_path)
    print("Correctness:", correctness_path)

    success = (
        passed_correctness == expected_correctness
        and passed_summary == expected_summary
        and len(raw_records) == expected_raw
    )

    if success:

        print(
            "\n[PASS] Prefill Attention benchmark completed"
        )

    else:

        print(
            "\n[WARNING] Some benchmark cases failed. "
            "Check CSV status and reason fields."
        )

        raise SystemExit(1)


if __name__ == "__main__":
    main()