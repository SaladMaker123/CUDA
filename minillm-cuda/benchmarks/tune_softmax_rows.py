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

from benchmarks.tune_softmax_group import get_items


ROOT_DIR = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT_DIR / "operators/softmax"
OUTPUT_DIR = SOURCE_DIR / "ncu/final"

BLOCK_SIZES = [32, 64, 128, 256]
VECS = [1, 2, 4, 8]
GROUP_SIZES = [8, 16, 32]
ROWS_PER_GROUP = [1, 2]

MAX_ITEMS = 64


def build_extension(fast_math=False):

    mode = "rows_fast" if fast_math else "rows"

    build_dir = (
        Path.home()
        / ".cache/minillm_softmax_tuning"
        / mode
    )

    build_dir.mkdir(parents=True, exist_ok=True)

    source = SOURCE_DIR / "softmax_tune_rows.cu"

    digest = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    sources = []
    declarations = []
    bindings = []

    for B in BLOCK_SIZES:
        for R in ROWS_PER_GROUP:

            name = f"softmaxTuneRowsB{B}R{R}"

            path = build_dir / f"rows_b{B}_r{R}.cu"

            content = (
                f"// Source hash: {digest}\n"
                f"#define TUNE_BLOCK_SIZE {B}\n"
                f"#define TUNE_ROWS_PER_GROUP {R}\n"
                f"#define TUNE_ENTRY {name}\n"
                f"#define softmaxTuneGroupKernel "
                f"softmaxTuneRowsR{R}Kernel\n"
                f'#include "{source.as_posix()}"\n'
            )

            write_if_changed(path, content)

            sources.append(str(path))

            declarations.append(
                f"at::Tensor {name}"
                "(at::Tensor X, int64_t vec, int64_t groupSize);"
            )

            bindings.append(
                f'    m.def("b{B}_r{R}", &{name});'
            )

    binding_path = build_dir / "bindings.cpp"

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

    cuda_flags = ["-O3"]

    if fast_math:
        cuda_flags.append("--use_fast_math")

    return load(
        name=f"minillm_softmax_{mode}_tune",
        sources=sources,
        extra_cflags=["-O3"],
        extra_cuda_cflags=cuda_flags,
        build_directory=str(build_dir),
        verbose=True,
    )


def get_op(ext, B, V, G, R):

    op = getattr(ext, f"b{B}_r{R}")

    return lambda x: op(x, V, G)


def check_correctness(fn, X, ref):

    Y = fn(X)

    torch.cuda.synchronize()

    torch.testing.assert_close(
        Y, ref,
        atol=1e-5,
        rtol=1e-3,
        equal_nan=True,
    )


def main():

    torch.manual_seed(42)

    rng = random.Random(42)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ext = build_extension()

    results = []

    passed = 0
    skipped = 0
    failed = 0
    boundary_count = 0

    print("\n========== ROWS_PER_GROUP Tuning ==========")
    print(f"GPU: {torch.cuda.get_device_name()}")
    print("Dtype: FP16")
    print("Time unit: us")
    print("Benchmark: CUDA Graph")
    print("Fast Math: OFF")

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
            (B, V, G, R)
            for B in BLOCK_SIZES
            for V in VECS
            for G in GROUP_SIZES
            for R in ROWS_PER_GROUP
        ]

        rng.shuffle(candidates)

        for B, V, G, R in candidates:

            key = (B, V, G, R)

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

            fn = get_op(ext, B, V, G, R)

            try:

                check_correctness(fn, X, ref)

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
                    f"B={B}, V={V}, G={G}, R={R}"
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

        best_by_rows = {}

        for R in ROWS_PER_GROUP:

            subset = {
                key: value
                for key, value in valid.items()
                if key[3] == R
            }

            if subset:
                best_by_rows[R] = min(
                    subset,
                    key=subset.get
                )

        if 1 not in best_by_rows:
            raise RuntimeError(
                f"Missing R1 baseline: M={M}, N={N}"
            )

        baseline_key = best_by_rows[1]
        baseline_time = valid[baseline_key]

        best_key = min(valid, key=valid.get)
        best_time = valid[best_key]

        print(f"\nM={M}, N={N}")

        print(
            f"{'ROWS':>8}"
            f"{'BLOCK':>8}"
            f"{'VEC':>8}"
            f"{'GROUP':>8}"
            f"{'ITEMS':>8}"
            f"{'Time(us)':>12}"
            f"{'Speedup':>12}"
        )

        for R in ROWS_PER_GROUP:

            if R not in best_by_rows:
                print(f"{R:>8}    FAIL")
                continue

            key = best_by_rows[R]

            B, V, G, _ = key

            elapsed = valid[key]

            print(
                f"{R:>8}"
                f"{B:>8}"
                f"{V:>8}"
                f"{G:>8}"
                f"{get_items(N, V, G):>8}"
                f"{elapsed:>12.3f}"
                f"{baseline_time / elapsed:>11.3f}x"
            )

        print(
            f"Best: B={best_key[0]}, "
            f"V={best_key[1]}, "
            f"G={best_key[2]}, "
            f"R={best_key[3]}, "
            f"Time={best_time:.3f} us, "
            f"Speedup={baseline_time / best_time:.3f}x",
            flush=True
        )

        # Check odd-row boundaries for the best R2 configuration
        if 2 in best_by_rows:

            B, V, G, R = best_by_rows[2]

            fn = get_op(ext, B, V, G, R)

            rows_per_block = (B // G) * R

            boundary_rows = sorted({
                1,
                3,
                rows_per_block - 1,
                rows_per_block + 1,
            })

            for test_m in boundary_rows:

                X_test = torch.randn(
                    test_m, N,
                    device="cuda",
                    dtype=torch.float16,
                )

                ref_test = torch.softmax(
                    X_test, dim=-1
                )

                check_correctness(
                    fn, X_test, ref_test
                )

                boundary_count += 1

        # Save all configurations
        for B, V, G, R in sorted(candidates):

            key = (B, V, G, R)

            elapsed = timings[key]

            same_config_base = timings.get(
                (B, V, G, 1)
            )

            items = get_items(N, V, G)

            rows_per_block = (B // G) * R

            results.append({
                "M": M,
                "N": N,
                "block_size": B,
                "vec": V,
                "group_size": G,
                "rows_per_group": R,
                "items_per_thread_per_row": items,
                "total_cache_items": items * R,
                "rows_per_block": rows_per_block,
                "grid_size": (
                    (M - 1) // rows_per_block + 1
                ),
                "time_us": elapsed,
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
                "best_for_rows": (
                    key == best_by_rows.get(R)
                ),
                "best": key == best_key,
            })

        del X, ref

    output = OUTPUT_DIR / "rows_per_group_tuning.csv"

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
    print(f"Boundary tests passed: {boundary_count}")
    print(f"CSV saved: {output}")


if __name__ == "__main__":
    main()
