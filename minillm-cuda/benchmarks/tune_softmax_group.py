import csv
import hashlib
import random
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from benchmarks.tune_softmax_block import (
    SHAPES,
    benchmark,
    write_if_changed,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT_DIR / "operators/softmax"

BUILD_DIR = (
    Path.home()
    / ".cache/minillm_softmax_tuning/group"
)

OUTPUT_DIR = SOURCE_DIR / "ncu/final"

BLOCK_SIZES = [32, 64, 128, 256]
VECS = [1, 2, 4, 8]
GROUP_SIZES = [1, 2, 4, 8, 16, 32]

MAX_ITEMS = 64


def build_extension():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    source = SOURCE_DIR / "softmax_tune_group.cu"

    digest = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    sources = []
    declarations = []
    bindings = []

    for B in BLOCK_SIZES:
        name = f"softmaxTuneGroupB{B}"

        path = BUILD_DIR / f"group_b{B}.cu"

        content = (
            f"// Source hash: {digest}\n"
            f"#define TUNE_BLOCK_SIZE {B}\n"
            f"#define TUNE_ENTRY {name}\n"
            f'#include "{source.as_posix()}"\n'
        )

        write_if_changed(path, content)

        sources.append(str(path))

        declarations.append(
            f"at::Tensor {name}"
            "(at::Tensor X, int64_t vec, int64_t groupSize);"
        )

        bindings.append(
            f'    m.def("b{B}", &{name});'
        )

    binding_path = BUILD_DIR / "bindings.cpp"

    content = (
        "#include <torch/extension.h>\n\n"
        + "\n".join(declarations)
        + "\n\n"
        + "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)\n"
        + "{\n"
        + "\n".join(bindings)
        + "\n}\n"
    )

    write_if_changed(binding_path, content)

    sources.append(str(binding_path))

    return load(
        name="minillm_softmax_group_tune",
        sources=sources,
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        build_directory=str(BUILD_DIR),
        verbose=True,
    )


def get_items(N, V, G):
    items = V

    while items * G < N:
        items *= 2

    return items


def main():
    torch.manual_seed(42)

    rng = random.Random(42)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    ext = build_extension()

    results = []

    passed = 0
    skipped = 0
    failed = 0

    print("\n========== GROUP_SIZE Tuning ==========")
    print(f"GPU: {torch.cuda.get_device_name()}")
    print("Dtype: FP16")
    print("Time unit: us")
    print("Benchmark: CUDA Graph")

    for M, N in SHAPES:

        if N > 1024:
            continue

        X = torch.randn(
            M, N,
            device="cuda",
            dtype=torch.float16,
        )

        ref = torch.softmax(X, dim=-1)

        timings = {}
        statuses = {}

        candidates = [
            (B, V, G)
            for B in BLOCK_SIZES
            for V in VECS
            for G in GROUP_SIZES
        ]

        rng.shuffle(candidates)

        for B, V, G in candidates:

            key = (B, V, G)

            items = get_items(N, V, G)

            if N % V != 0 or X.data_ptr() % (2 * V) != 0:
                timings[key] = None
                statuses[key] = "SKIP_ALIGNMENT"

                skipped += 1
                continue

            if items > MAX_ITEMS:
                timings[key] = None
                statuses[key] = "SKIP_CAPACITY"

                skipped += 1
                continue

            op = getattr(ext, f"b{B}")

            fn = lambda x, op=op, v=V, g=G: op(x, v, g)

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

                timings[key] = elapsed
                statuses[key] = "PASS"

                passed += 1

            except AssertionError as error:
                timings[key] = None
                statuses[key] = "INCORRECT"

                failed += 1

                print(
                    f"\nIncorrect: M={M}, N={N}, "
                    f"B={B}, V={V}, G={G}"
                )

                print(error)

            except RuntimeError as error:
                message = str(error).lower()

                if (
                    "too many resources requested" in message
                    or "invalid configuration argument" in message
                ):
                    timings[key] = None
                    statuses[key] = "RESOURCE_LIMIT"

                    failed += 1
                else:
                    raise

        valid = {
            key: value
            for key, value in timings.items()
            if value is not None
        }

        baseline = {
            key: value
            for key, value in valid.items()
            if key[2] == 32
        }

        if not valid or not baseline:
            raise RuntimeError(
                f"Missing valid baseline: M={M}, N={N}"
            )

        baseline_key = min(baseline, key=baseline.get)
        baseline_time = baseline[baseline_key]

        best_key = min(valid, key=valid.get)
        best_time = valid[best_key]

        print(f"\nM={M}, N={N}")

        print(
            f"{'GROUP':>8}"
            f"{'BLOCK':>8}"
            f"{'VEC':>8}"
            f"{'ITEMS':>8}"
            f"{'Time(us)':>12}"
            f"{'Speedup':>12}"
        )

        for G in GROUP_SIZES:

            group_valid = {
                key: value
                for key, value in valid.items()
                if key[2] == G
            }

            if not group_valid:
                print(f"{G:>8}    SKIP")
                continue

            group_best = min(
                group_valid,
                key=group_valid.get
            )

            B, V, _ = group_best
            elapsed = group_valid[group_best]

            print(
                f"{G:>8}"
                f"{B:>8}"
                f"{V:>8}"
                f"{get_items(N, V, G):>8}"
                f"{elapsed:>12.3f}"
                f"{baseline_time / elapsed:>11.3f}x"
            )

        print(
            f"Best: B={best_key[0]}, "
            f"V={best_key[1]}, "
            f"G={best_key[2]}, "
            f"Time={best_time:.3f} us, "
            f"Speedup={baseline_time / best_time:.3f}x",
            flush=True
        )

        for B, V, G in sorted(candidates):

            key = (B, V, G)

            elapsed = timings[key]

            same_config_base = timings.get(
                (B, V, 32)
            )

            results.append({
                "M": M,
                "N": N,
                "block_size": B,
                "vec": V,
                "group_size": G,
                "items_per_thread": get_items(N, V, G),
                "groups_per_block": B // G,
                "grid_size": (M - 1) // (B // G) + 1,
                "time_us": elapsed,
                "baseline_block": baseline_key[0],
                "baseline_vec": baseline_key[1],
                "baseline_us": baseline_time,
                "speedup": (
                    baseline_time / elapsed
                    if elapsed is not None
                    else None
                ),
                "same_config_speedup": (
                    same_config_base / elapsed
                    if elapsed is not None
                    and same_config_base is not None
                    else None
                ),
                "status": statuses[key],
                "best": key == best_key,
            })

        del X, ref

    output = OUTPUT_DIR / "group_size_tuning.csv"

    with output.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n========== Summary ==========")
    print(f"PASS: {passed}")
    print(f"SKIP: {skipped}")
    print(f"FAIL: {failed}")
    print(f"CSV saved: {output}")


if __name__ == "__main__":
    main()
