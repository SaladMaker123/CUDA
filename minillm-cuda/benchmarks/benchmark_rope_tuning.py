import random
import statistics

import torch

from minillm.extension import (
    get_extension,
    rope_v0,
    rope_v1,
    rope_v2,
    rope_v4,
    rope_v5,
    rope_v3_with_block_size,
)

from tests.test_rope import make_inputs


BLOCK_SIZES = [
    32,
    64,
    128,
    256,
    512,
]

TOKEN_COUNTS = [
    1, 2, 4, 8, 16, 32, 37,
    64, 128, 256, 512,
    1024, 2048, 4096,
]

HEAD_DIMS = [64, 128]

WARMUP = 20
GRAPH_BATCH = 16
REPEAT = 20
ROUNDS = 3


def make_candidates(inputs):
    candidates = {}

    for B in BLOCK_SIZES:
        candidates[f"V3-B{B}"] = (
            lambda B=B:
            rope_v3_with_block_size(*inputs, B)
        )

    versions = {
        "V0": rope_v0,
        "V1": rope_v1,
        "V2": rope_v2,
        "V4": rope_v4,
        "V5": rope_v5,
    }

    for name, fn in versions.items():
        candidates[name] = (
            lambda fn=fn: fn(*inputs)
        )

    return candidates


def capture_graph(fn):
    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    # Warmup on a side stream
    with torch.cuda.stream(stream):
        for _ in range(WARMUP):
            fn()

    torch.cuda.current_stream().wait_stream(stream)

    torch.cuda.synchronize()

    # Capture multiple operator invocations
    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph, stream=stream):
        for _ in range(GRAPH_BATCH):
            fn()

    return graph


def benchmark_graph(graph):
    for _ in range(3):
        graph.replay()

    torch.cuda.synchronize()

    starts = [
        torch.cuda.Event(enable_timing=True)
        for _ in range(REPEAT)
    ]

    ends = [
        torch.cuda.Event(enable_timing=True)
        for _ in range(REPEAT)
    ]

    for i in range(REPEAT):
        starts[i].record()

        graph.replay()

        ends[i].record()

    torch.cuda.synchronize()

    times = [
        starts[i].elapsed_time(ends[i])
        * 1000.0 / GRAPH_BATCH
        for i in range(REPEAT)
    ]

    return statistics.median(times)


def benchmark_shape(T, D):
    inputs = make_inputs(
        T, 14, 2, D, torch.float16
    )

    candidates = make_candidates(inputs)

    graphs = {
        name: capture_graph(fn)
        for name, fn in candidates.items()
    }

    results = {
        name: []
        for name in candidates
    }

    # Randomize benchmark order in every round
    for r in range(ROUNDS):
        names = list(candidates)

        random.shuffle(names)

        for name in names:
            latency = benchmark_graph(
                graphs[name]
            )

            results[name].append(latency)

    medians = {
        name: statistics.median(times)
        for name, times in results.items()
    }

    ranked = sorted(
        medians,
        key=medians.get
    )

    best = ranked[0]

    baseline = medians["V3-B256"]

    print(
        f"\n========== T={T}, D={D} ==========",
        flush=True
    )

    print(
        f"{'Method':<14}"
        f"{'Round1':>10}"
        f"{'Round2':>10}"
        f"{'Round3':>10}"
        f"{'Median':>10}"
        f"{'Speedup':>10}"
    )

    print("-" * 64)

    for name in ranked:
        times = results[name]

        latency = medians[name]

        speedup = baseline / latency

        print(
            f"{name:<14}"
            f"{times[0]:>10.3f}"
            f"{times[1]:>10.3f}"
            f"{times[2]:>10.3f}"
            f"{latency:>10.3f}"
            f"{speedup:>9.3f}x"
        )

    print(
        f"Best: {best} | "
        f"{medians[best]:.3f} us"
    )

    # Identify candidates within 3% of the best
    near_best = [
        name for name in ranked
        if medians[name] <= medians[best] * 1.03
    ]

    print(
        "Within 3%:",
        ", ".join(near_best),
        flush=True
    )

    del graphs

    return best, medians[best], baseline


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    random.seed(42)

    get_extension()

    print("========== RoPE Parameter Tuning ==========")
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Dtype: FP16")
    print("Graph Batch:", GRAPH_BATCH)
    print("Repeat:", REPEAT)
    print("Rounds:", ROUNDS)
    print("Latency unit: us")

    summary = []

    for D in HEAD_DIMS:
        for T in TOKEN_COUNTS:
            best, latency, baseline = benchmark_shape(
                T, D
            )

            summary.append(
                (T, D, best, latency, baseline)
            )

    print("\n========== Tuning Summary ==========")

    print(
        f"{'T':>6}"
        f"{'D':>6}"
        f"{'Best':>14}"
        f"{'Best(us)':>12}"
        f"{'B256(us)':>12}"
        f"{'Speedup':>10}"
    )

    for T, D, best, latency, baseline in summary:
        print(
            f"{T:>6}"
            f"{D:>6}"
            f"{best:>14}"
            f"{latency:>12.3f}"
            f"{baseline:>12.3f}"
            f"{baseline / latency:>9.3f}x"
        )

    print("\nParameter tuning completed.")


if __name__ == "__main__":
    main()
