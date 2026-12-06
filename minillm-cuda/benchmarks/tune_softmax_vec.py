import csv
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
    / ".cache/minillm_softmax_tuning/vec"
)

OUTPUT_DIR = SOURCE_DIR / "ncu/final"

VECS = [1, 2, 4, 8]

WARP_BLOCKS = [32, 64, 128, 256]
LONG_BLOCKS = [128, 256, 512]


def build_extension():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    binding = BUILD_DIR / "bindings.cpp"

    write_if_changed(binding, """
#include <torch/extension.h>

at::Tensor softmaxTune(
    at::Tensor X,
    int64_t blockSize,
    int64_t vec
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("softmax", &softmaxTune);
}
""")

    return load(
        name="minillm_softmax_vec_tune",
        sources=[
            str(SOURCE_DIR / "softmax_tune.cu"),
            str(binding),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        build_directory=str(BUILD_DIR),
        verbose=True,
    )


def main():
    torch.manual_seed(42)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ext = build_extension()

    results = []

    print("\n========== VEC Tuning ==========")
    print(f"GPU: {torch.cuda.get_device_name()}")
    print("Dtype: FP16")
    print("Time unit: us")
    print("Benchmark: CUDA Graph\n")

    passed = 0
    skipped = 0
    failed = 0

    for M, N in SHAPES:
        blocks = WARP_BLOCKS if N <= 1024 else LONG_BLOCKS
        impl = "warp" if N <= 1024 else "block"

        X = torch.randn(
            M, N,
            device="cuda",
            dtype=torch.float16,
        )

        ref = torch.softmax(X, dim=-1)

        timings = {}
        statuses = {}

        print(f"\nM={M}, N={N}, impl={impl}")

        print(
            f"{'BLOCK':>8}"
            f"{'VEC=1':>12}"
            f"{'VEC=2':>12}"
            f"{'VEC=4':>12}"
            f"{'VEC=8':>12}"
        )

        for B in blocks:
            line = f"{B:>8}"

            for V in VECS:
                key = (B, V)

                if N % V != 0 or X.data_ptr() % (2 * V) != 0:
                    timings[key] = None
                    statuses[key] = "SKIP_ALIGNMENT"

                    skipped += 1
                    line += f"{'SKIP':>12}"
                    continue

                fn = lambda x, b=B, v=V: ext.softmax(x, b, v)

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
                    line += f"{elapsed:>12.3f}"

                except AssertionError as error:
                    timings[key] = None
                    statuses[key] = "INCORRECT"

                    failed += 1
                    line += f"{'FAIL':>12}"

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
                        line += f"{'FAIL':>12}"
                    else:
                        raise

            print(line, flush=True)

        valid = {
            key: value
            for key, value in timings.items()
            if value is not None
        }

        baseline_vec = 2 if N % 2 == 0 else 1
        baseline_key = (256, baseline_vec)

        if not valid or baseline_key not in valid:
            raise RuntimeError(
                f"Missing valid baseline: M={M}, N={N}"
            )

        baseline_time = valid[baseline_key]

        best_key = min(valid, key=valid.get)
        best_time = valid[best_key]

        print(
            f"Best: BLOCK={best_key[0]}, "
            f"VEC={best_key[1]}, "
            f"Time={best_time:.3f} us, "
            f"Speedup={baseline_time / best_time:.3f}x"
        )

        for B in blocks:
            for V in VECS:
                key = (B, V)
                elapsed = timings[key]

                same_block_base = timings.get(
                    (B, baseline_vec)
                )

                results.append({
                    "M": M,
                    "N": N,
                    "impl": impl,
                    "block_size": B,
                    "vec": V,
                    "vector_bits": V * 16,
                    "time_us": elapsed,
                    "baseline_us": baseline_time,
                    "speedup": (
                        baseline_time / elapsed
                        if elapsed is not None else None
                    ),
                    "same_block_speedup": (
                        same_block_base / elapsed
                        if elapsed is not None
                        and same_block_base is not None
                        else None
                    ),
                    "status": statuses[key],
                    "best": key == best_key,
                })

        del X, ref

    output = OUTPUT_DIR / "vec_tuning.csv"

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
