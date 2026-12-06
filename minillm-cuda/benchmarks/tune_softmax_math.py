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

WARP_BLOCKS = [32, 64, 128, 256]
LONG_BLOCKS = [128, 256, 512]

VECS = [1, 2, 4, 8]
GROUP_SIZES = [8, 16, 32]

MODES = ["OFF", "ON"]
MAX_ITEMS = 64


def build_extension(fast_math):

    tag = "fast" if fast_math else "normal"

    build_dir = (
        Path.home()
        / ".cache/minillm_softmax_tuning"
        / f"math_{tag}"
    )

    build_dir.mkdir(parents=True, exist_ok=True)

    sources = []
    declarations = []
    bindings = []

    # Short-row group kernels
    source = SOURCE_DIR / "softmax_tune_group.cu"

    digest = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    for B in WARP_BLOCKS:

        name = f"softmaxMath_{tag}_B{B}"

        path = build_dir / f"group_b{B}.cu"

        content = (
            f"// Source hash: {digest}\n"
            f"#define TUNE_BLOCK_SIZE {B}\n"
            f"#define TUNE_ENTRY {name}\n"
            f"#define softmaxTuneGroupKernel "
            f"softmaxMathGroup_{tag}_B{B}Kernel\n"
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

    # Long-row block kernels
    source = SOURCE_DIR / "softmax_tune.cu"

    digest = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    name = f"softmaxMathBlock_{tag}"

    path = build_dir / "long_block.cu"

    content = (
        f"// Source hash: {digest}\n"
        f"#define softmaxTune {name}\n"
        f"#define softmaxTuneBlockKernel "
        f"softmaxMathBlock_{tag}Kernel\n"
        f"#define softmaxTuneWarpKernel "
        f"softmaxMathWarp_{tag}Kernel\n"
        f'#include "{source.as_posix()}"\n'
    )

    write_if_changed(path, content)

    sources.append(str(path))

    declarations.append(
        f"at::Tensor {name}"
        "(at::Tensor X, int64_t blockSize, int64_t vec);"
    )

    bindings.append(
        f'    m.def("long_block", &{name});'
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
        name=f"minillm_softmax_math_{tag}",
        sources=sources,
        extra_cflags=["-O3"],
        extra_cuda_cflags=cuda_flags,
        build_directory=str(build_dir),
        verbose=True,
    )


def get_op(ext, B, V, G):

    if G == 0:
        return lambda x: ext.long_block(x, B, V)

    op = getattr(ext, f"b{B}")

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


def make_special_input(N):

    X = torch.randn(
        7, N,
        device="cuda",
        dtype=torch.float16,
    )

    # Large finite values
    X[0].mul_(20)

    # All zeros
    X[1].zero_()

    # Negative infinity with one finite value
    X[2].fill_(-float("inf"))
    X[2, 0] = 0

    # All negative infinity
    X[3].fill_(-float("inf"))

    # Positive infinity
    X[4, 0] = float("inf")

    # NaN
    X[5, 0] = float("nan")

    # Extreme FP16 values
    X[6].fill_(-65504)
    X[6, 0] = 65504

    return X


def main():

    torch.manual_seed(42)

    rng = random.Random(42)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    extensions = {
        "OFF": build_extension(False),
        "ON": build_extension(True),
    }

    results = []

    passed = 0
    skipped = 0
    failed = 0

    print("\n========== Fast Math Tuning ==========")
    print(f"GPU: {torch.cuda.get_device_name()}")
    print("Dtype: FP16")
    print("Time unit: us")
    print("Benchmark: CUDA Graph")

    for M, N in SHAPES:

        X = torch.randn(
            M, N,
            device="cuda",
            dtype=torch.float16,
        )

        ref = torch.softmax(X, dim=-1)

        X_special = make_special_input(N)

        ref_special = torch.softmax(
            X_special, dim=-1
        )

        if N <= 1024:

            candidates = [
                (B, V, G)
                for B in WARP_BLOCKS
                for V in VECS
                for G in GROUP_SIZES
            ]

            impl = "group"

        else:

            candidates = [
                (B, V, 0)
                for B in LONG_BLOCKS
                for V in VECS
            ]

            impl = "block"

        rng.shuffle(candidates)

        timings = {}
        statuses = {}

        for B, V, G in candidates:

            skip_reason = None

            if (
                N % V != 0
                or X.data_ptr() % (2 * V) != 0
                or X_special.data_ptr() % (2 * V) != 0
            ):

                skip_reason = "SKIP_ALIGNMENT"

            elif G > 0 and get_items(N, V, G) > MAX_ITEMS:

                skip_reason = "SKIP_CAPACITY"

            modes = MODES.copy()

            rng.shuffle(modes)

            for mode in modes:

                key = (B, V, G, mode)

                if skip_reason is not None:

                    timings[key] = None
                    statuses[key] = skip_reason

                    skipped += 1
                    continue

                fn = get_op(
                    extensions[mode],
                    B, V, G
                )

                try:

                    # Random input correctness
                    check_correctness(fn, X, ref)

                    # Special values and odd-row boundary
                    check_correctness(
                        fn, X_special, ref_special
                    )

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
                        f"B={B}, V={V}, G={G}, "
                        f"Math={mode}"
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

        best_by_mode = {}

        for mode in MODES:

            subset = {
                key: value
                for key, value in valid.items()
                if key[3] == mode
            }

            if subset:

                best_by_mode[mode] = min(
                    subset,
                    key=subset.get
                )

        if "OFF" not in best_by_mode:

            raise RuntimeError(
                f"Missing OFF baseline: M={M}, N={N}"
            )

        baseline_key = best_by_mode["OFF"]

        baseline_time = valid[baseline_key]

        best_key = min(valid, key=valid.get)

        best_time = valid[best_key]

        print(f"\nM={M}, N={N}, impl={impl}")

        print(
            f"{'MATH':>8}"
            f"{'BLOCK':>8}"
            f"{'VEC':>8}"
            f"{'GROUP':>8}"
            f"{'Time(us)':>12}"
            f"{'Speedup':>12}"
        )

        for mode in MODES:

            if mode not in best_by_mode:

                print(f"{mode:>8}    FAIL")
                continue

            key = best_by_mode[mode]

            B, V, G, _ = key

            elapsed = valid[key]

            print(
                f"{mode:>8}"
                f"{B:>8}"
                f"{V:>8}"
                f"{G:>8}"
                f"{elapsed:>12.3f}"
                f"{baseline_time / elapsed:>11.3f}x"
            )

        print(
            f"Best: B={best_key[0]}, "
            f"V={best_key[1]}, "
            f"G={best_key[2]}, "
            f"Math={best_key[3]}, "
            f"Time={best_time:.3f} us, "
            f"Speedup={baseline_time / best_time:.3f}x",
            flush=True
        )

        for B, V, G in sorted(candidates):

            for mode in MODES:

                key = (B, V, G, mode)

                elapsed = timings[key]

                same_config_base = timings.get(
                    (B, V, G, "OFF")
                )

                results.append({
                    "M": M,
                    "N": N,
                    "impl": impl,
                    "block_size": B,
                    "vec": V,
                    "group_size": G,
                    "rows_per_group": 1,
                    "fast_math": mode,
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
                    "best_for_mode": (
                        key == best_by_mode.get(mode)
                    ),
                    "best": key == best_key,
                })

        del X, ref, X_special, ref_special

    output = OUTPUT_DIR / "fast_math_tuning.csv"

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
