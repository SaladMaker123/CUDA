import csv
import os
import re
import statistics
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


ROOT_DIR = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT_DIR / "operators/softmax"

BUILD_DIR = (
    Path.home()
    / ".cache"
    / "minillm_softmax_tuning"
    / "block"
)

OUTPUT_DIR = SOURCE_DIR / "ncu/final"

BLOCK_SIZES = [32, 64, 128, 256, 512, 1024]

GRAPH_ITERS = 64
REPEATS = 7

SHAPES = [
    (14, 37),
    (14, 128),
    (14, 512),
    (14, 1024),
    (14, 4096),
    (14, 32768),
    (518, 37),
    (1792, 128),
    (7168, 512),
    (28672, 2048),
    (49152, 1024),

    # Additional short-row workloads
    (32768, 37),
    (32768, 128),
]


def write_if_changed(path, content):
    if not path.exists() or path.read_text() != content:
        path.write_text(content)


# Generate CUDA candidates
def build_extension():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    sources = []
    declarations = []
    bindings = []

    for version in [2, 5]:
        original = (
            SOURCE_DIR / f"softmax_v{version}.cu"
        ).read_text()

        for block_size in BLOCK_SIZES:
            content, count = re.subn(
                r"(\bconstexpr\s+int\s+BLOCK_SIZE\s*=\s*)256(\s*;)",
                lambda m: (
                    m.group(1)
                    + str(block_size)
                    + m.group(2)
                ),
                original,
            )

            if count != 1:
                raise RuntimeError(
                    f"Cannot locate BLOCK_SIZE in V{version}"
                )

            # Rename version-specific symbols
            content = re.sub(
                rf"softmaxV{version}",
                lambda m: (
                    m.group(0) + f"B{block_size}"
                ),
                content,
                flags=re.IGNORECASE,
            )

            # Keep V5 fallback fixed at V2 B256
            if version == 5:
                content = re.sub(
                    r"\bsoftmaxV2\b",
                    "softmaxV2B256",
                    content,
                )

            name = f"softmaxV{version}B{block_size}"

            path = (
                BUILD_DIR
                / f"v{version}_b{block_size}.cu"
            )

            write_if_changed(path, content)
            sources.append(str(path))

            declarations.append(
                f"at::Tensor {name}(at::Tensor X);"
            )

            bindings.append(
                f'    m.def("v{version}_b{block_size}", &{name});'
            )

    binding_source = (
        "#include <torch/extension.h>\n\n"
        + "\n".join(declarations)
        + "\n\n"
        + "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)\n"
        + "{\n"
        + "\n".join(bindings)
        + "\n}\n"
    )

    binding_path = BUILD_DIR / "bindings.cpp"

    write_if_changed(
        binding_path,
        binding_source,
    )

    sources.append(str(binding_path))

    return load(
        name="minillm_softmax_block_tune",
        sources=sources,
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        build_directory=str(BUILD_DIR),
        verbose=True,
    )


# CUDA Graph benchmark
def benchmark(fn, X):
    current = torch.cuda.current_stream()
    warmup_stream = torch.cuda.Stream()

    warmup_stream.wait_stream(current)

    with torch.cuda.stream(warmup_stream):
        for _ in range(10):
            Y = fn(X)

    current.wait_stream(warmup_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):
        for _ in range(GRAPH_ITERS):
            Y = fn(X)

    graph.replay()
    torch.cuda.synchronize()

    times = []

    start = torch.cuda.Event(
        enable_timing=True
    )

    end = torch.cuda.Event(
        enable_timing=True
    )

    for _ in range(REPEATS):
        start.record()

        graph.replay()

        end.record()
        end.synchronize()

        elapsed = (
            start.elapsed_time(end)
            * 1000.0
            / GRAPH_ITERS
        )

        times.append(elapsed)

    return statistics.median(times)


def main():
    torch.manual_seed(42)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ext = build_extension()

    results = []

    print("\n========== BLOCK_SIZE Tuning ==========")
    print(f"GPU: {torch.cuda.get_device_name()}")
    print("Dtype: FP16")
    print("Time unit: us")
    print("Benchmark: CUDA Graph")
    print()

    header = (
        f"{'M':>8}"
        f"{'N':>8}"
        f"{'Base':>8}"
    )

    for block_size in BLOCK_SIZES:
        header += f"{block_size:>11}"

    header += f"{'Best':>9}{'Speedup':>11}"

    print(header)
    print("-" * len(header))

    for M, N in SHAPES:
        version = 5 if N <= 1024 else 2

        X = torch.randn(
            M, N,
            device="cuda",
            dtype=torch.float16,
        )

        ref = torch.softmax(X, dim=-1)

        timings = {}
        statuses = {}

        for block_size in BLOCK_SIZES:
            fn = getattr(
                ext,
                f"v{version}_b{block_size}"
            )

            try:
                Y = fn(X)

                torch.cuda.synchronize()

                torch.testing.assert_close(
                    Y, ref,
                    atol=1e-5,
                    rtol=1e-3,
                    equal_nan=True,
                )

                del Y

                elapsed = benchmark(fn, X)

                timings[block_size] = elapsed
                statuses[block_size] = "PASS"

            except AssertionError as error:
                timings[block_size] = None
                statuses[block_size] = "INCORRECT"

                print(
                    f"\nIncorrect: V{version}, "
                    f"M={M}, N={N}, "
                    f"B={block_size}"
                )
                print(error)

            except RuntimeError as error:
                message = str(error).lower()

                if (
                    "too many resources requested"
                    in message
                    or "invalid configuration argument"
                    in message
                ):
                    timings[block_size] = None
                    statuses[block_size] = "RESOURCE_LIMIT"
                else:
                    raise

        valid = {
            b: t
            for b, t in timings.items()
            if t is not None
        }

        if not valid or 256 not in valid:
            raise RuntimeError(
                f"Missing valid baseline: M={M}, N={N}"
            )

        best_block = min(
            valid,
            key=valid.get
        )

        best_time = valid[best_block]
        baseline_time = valid[256]

        speedup = baseline_time / best_time

        line = (
            f"{M:>8}"
            f"{N:>8}"
            f'{"V" + str(version):>8}'
        )

        for block_size in BLOCK_SIZES:
            elapsed = timings[block_size]

            if elapsed is None:
                line += f"{'FAIL':>11}"
            else:
                line += f"{elapsed:>11.3f}"

            results.append({
                "M": M,
                "N": N,
                "version": f"v{version}",
                "block_size": block_size,
                "time_us": elapsed,
                "baseline_us": baseline_time,
                "speedup": (
                    baseline_time / elapsed
                    if elapsed is not None
                    else None
                ),
                "status": statuses[block_size],
                "best": block_size == best_block,
            })

        line += (
            f"{best_block:>9}"
            f"{speedup:>10.3f}x"
        )

        print(line, flush=True)

        del X, ref

    output = OUTPUT_DIR / "block_size_tuning.csv"

    with output.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "M",
                "N",
                "version",
                "block_size",
                "time_us",
                "baseline_us",
                "speedup",
                "status",
                "best",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nCSV saved: {output}")


if __name__ == "__main__":
    main()
