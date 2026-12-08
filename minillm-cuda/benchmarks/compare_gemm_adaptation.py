import csv
import statistics
import tempfile
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


ROOT = Path(__file__).resolve().parents[2]

OLD_SOURCE = (
    ROOT / "operators/gemm/inference/reference/hgemm-v10.cu"
)

NEW_SOURCE = (
    ROOT / "operators/gemm/inference/gemm_v0.cu"
)

OUTPUT_DIR = (
    ROOT / "operators/gemm/inference/results"
)

SIZES = [1024, 2048, 4096, 8192]

WARMUP = 10
REPEAT = 20
ROUNDS = 3


BINDINGS = r'''
#include <torch/extension.h>

void launchOld32(
    at::Tensor X,
    at::Tensor B,
    at::Tensor Y
);

void launchOld16(
    at::Tensor X,
    at::Tensor B,
    at::Tensor Y
);

void launchAdapted(
    at::Tensor X,
    at::Tensor W,
    at::Tensor Y
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("old32", &launchOld32);
    m.def("old16", &launchOld16);
    m.def("adapted", &launchAdapted);
}
'''


COMMON_HEADERS = r'''
#include <ATen/ATen.h>
#include <c10/util/Half.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
'''


OLD_LAUNCHERS = r'''
void launchOld32(
    at::Tensor X,
    at::Tensor B,
    at::Tensor Y
)
{
    const c10::cuda::CUDAGuard guard(X.device());

    const int M = X.size(0);
    const int N = B.size(1);
    const int K = X.size(1);

    const auto* XPtr =
        reinterpret_cast<const __half*>(
            X.data_ptr<at::Half>()
        );

    const auto* BPtr =
        reinterpret_cast<const __half*>(
            B.data_ptr<at::Half>()
        );

    const dim3 block(Config0::THREADS);

    const dim3 grid(
        N / Config0::BN,
        M / Config0::BM
    );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            X.get_device()
        ).stream();

    hgemmV10<Config0>
        <<<grid, block, Config0::SMEM_BYTES, stream>>>(
            XPtr,
            BPtr,
            Y.data_ptr<float>(),
            M, N, K
        );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


void launchOld16(
    at::Tensor X,
    at::Tensor B,
    at::Tensor Y
)
{
    const c10::cuda::CUDAGuard guard(X.device());

    const int M = X.size(0);
    const int N = B.size(1);
    const int K = X.size(1);

    const auto* XPtr =
        reinterpret_cast<const __half*>(
            X.data_ptr<at::Half>()
        );

    const auto* BPtr =
        reinterpret_cast<const __half*>(
            B.data_ptr<at::Half>()
        );

    auto* YPtr =
        reinterpret_cast<__half*>(
            Y.data_ptr<at::Half>()
        );

    const dim3 block(Config0::THREADS);

    const dim3 grid(
        N / Config0::BN,
        M / Config0::BM
    );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            X.get_device()
        ).stream();

    hgemmV10Half<Config0>
        <<<grid, block, Config0::SMEM_BYTES, stream>>>(
            XPtr,
            BPtr,
            YPtr,
            M, N, K
        );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''


NEW_LAUNCHER = r'''
void launchAdapted(
    at::Tensor X,
    at::Tensor W,
    at::Tensor Y
)
{
    const c10::cuda::CUDAGuard guard(X.device());

    const int M = X.size(0);
    const int N = W.size(0);
    const int K = X.size(1);

    const auto* XPtr =
        reinterpret_cast<const __half*>(
            X.data_ptr<at::Half>()
        );

    const auto* WPtr =
        reinterpret_cast<const __half*>(
            W.data_ptr<at::Half>()
        );

    auto* YPtr =
        reinterpret_cast<__half*>(
            Y.data_ptr<at::Half>()
        );

    const dim3 block(THREADS);

    const dim3 grid(
        (N + BN - 1) / BN,
        (M + BM - 1) / BM
    );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(
            X.get_device()
        ).stream();

    gemmV0Kernel<<<grid, block, 0, stream>>>(
        XPtr,
        WPtr,
        YPtr,
        M, N, K,
        true,
        true
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''


def replace_checked(text, old, new, count):

    actual = text.count(old)

    assert actual == count, (
        f"Unexpected source structure: {old}, "
        f"expected {count}, found {actual}"
    )

    return text.replace(old, new)


def build_extension(build_dir):

    source = OLD_SOURCE.read_text()

    assert source.count("// GEMM Kernel") == 1
    assert source.count("// Kernel Launcher") == 1

    prefix, rest = source.split(
        "// GEMM Kernel", 1
    )

    kernel, _ = rest.split(
        "// Kernel Launcher", 1
    )

    prefix = replace_checked(
        prefix,
        '#include "utils.h"',
        COMMON_HEADERS,
        1,
    )

    # Only modify the output type and store
    half_kernel = replace_checked(
        kernel,
        "void hgemmV10(",
        "void hgemmV10Half(",
        1,
    )

    half_kernel = replace_checked(
        half_kernel,
        "float* __restrict__ C",
        "__half* __restrict__ C",
        1,
    )

    half_kernel = replace_checked(
        half_kernel,
        "reinterpret_cast<float2*>",
        "reinterpret_cast<__half2*>",
        2,
    )

    half_kernel = replace_checked(
        half_kernel,
        "make_float2(",
        "__floats2half2_rn(",
        2,
    )

    old_file = build_dir / "compare_old.cu"
    new_file = build_dir / "compare_adapted.cu"
    binding_file = build_dir / "bindings.cpp"

    old_file.write_text(
        prefix
        + "\n"
        + kernel
        + "\n"
        + half_kernel
        + "\n"
        + OLD_LAUNCHERS
    )

    new_file.write_text(
        NEW_SOURCE.read_text()
        + "\n"
        + NEW_LAUNCHER
    )

    binding_file.write_text(BINDINGS)

    return load(
        name="gemm_adaptation_compare",
        sources=[
            str(binding_file),
            str(old_file),
            str(new_file),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        build_directory=str(build_dir),
        with_cuda=True,
        verbose=True,
    )


def benchmark(fn):

    for _ in range(WARMUP):
        fn()

    torch.cuda.synchronize()

    start = torch.cuda.Event(
        enable_timing=True
    )

    end = torch.cuda.Event(
        enable_timing=True
    )

    times = []

    for _ in range(REPEAT):

        start.record()

        fn()

        end.record()
        end.synchronize()

        times.append(
            start.elapsed_time(end) * 1000
        )

    return statistics.median(times)


def check_correctness(X, W, Y32, Y16, YA):

    size = X.size(0)

    indices = torch.tensor(
        [0, 15, 16, 63, 64, 127, 128, size - 1],
        device="cuda",
    )

    ref = (
        X[indices].float()
        @ W[indices].float().T
    )

    rows = indices[:, None]
    cols = indices[None, :]

    torch.testing.assert_close(
        Y32[rows, cols],
        ref,
        atol=1e-3,
        rtol=1e-3,
    )

    for Y in [Y16, YA]:

        torch.testing.assert_close(
            Y[rows, cols],
            ref.half(),
            atol=1e-2,
            rtol=5e-3,
        )

    print("Sample correctness: PASS")


def tflops(size, us):

    return 2.0 * size ** 3 / (us * 1e6)


@torch.inference_mode()
def run(ext):

    results = []

    for size in SIZES:

        print(
            f"\n========== {size}^3 =========="
        )

        X = torch.randn(
            (size, size),
            device="cuda",
            dtype=torch.float16,
        ).mul_(0.2)

        W = torch.randn(
            (size, size),
            device="cuda",
            dtype=torch.float16,
        ).mul_(0.2)

        # Prepare the old weight layout outside timing
        B = W.T.contiguous()

        for tensor in (X, W, B):
            assert tensor.data_ptr() % 16 == 0

        Y32 = torch.empty(
            (size, size),
            device="cuda",
            dtype=torch.float32,
        )

        Y16 = torch.empty_like(X)
        YA = torch.empty_like(X)

        tasks = {
            "old32": lambda: ext.old32(X, B, Y32),
            "old16": lambda: ext.old16(X, B, Y16),
            "adapted": lambda: ext.adapted(X, W, YA),
        }

        for fn in tasks.values():
            fn()

        torch.cuda.synchronize()

        check_correctness(
            X, W, Y32, Y16, YA
        )

        names = list(tasks)

        records = {
            name: [] for name in names
        }

        # Rotate test order between rounds
        for r in range(ROUNDS):

            order = names[r:] + names[:r]

            for name in order:

                us = benchmark(tasks[name])

                records[name].append(us)

        times = {
            name: statistics.median(values)
            for name, values in records.items()
        }

        old32 = times["old32"]
        old16 = times["old16"]
        adapted = times["adapted"]

        for name, us in times.items():

            print(
                f"{name:10s} "
                f"{us:12.3f} us "
                f"{tflops(size, us):10.3f} TFLOPS"
            )

        print(
            f"Adapted / Old-FP16 performance: "
            f"{old16 / adapted * 100:.2f}%"
        )

        results.append({
            "M": size,
            "N": size,
            "K": size,
            "old_fp32_us": old32,
            "old_fp16_us": old16,
            "adapted_fp16_us": adapted,
            "old_fp32_tflops": tflops(size, old32),
            "old_fp16_tflops": tflops(size, old16),
            "adapted_fp16_tflops": tflops(size, adapted),
            "adapted_vs_old_fp32_pct": (
                old32 / adapted * 100
            ),
            "adapted_vs_old_fp16_pct": (
                old16 / adapted * 100
            ),
        })

        del tasks
        del X, W, B, Y32, Y16, YA

    return results


def main():

    torch.manual_seed(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    assert OLD_SOURCE.is_file()
    assert NEW_SOURCE.is_file()

    print("GPU:", torch.cuda.get_device_name())
    print("Block Tile: 128 x 128 x 32")
    print("Warp Tile: 64 x 32")
    print("Benchmark: Warm Event")
    print("L2 Cache Flush: Disabled")
    print("Output allocation: Outside timing")

    with tempfile.TemporaryDirectory(
        prefix="gemm_adaptation_"
    ) as tmp:

        ext = build_extension(Path(tmp))

        results = run(ext)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        OUTPUT_DIR / "gemm_adaptation_compare.csv"
    )

    with output.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0]),
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved:", output)


if __name__ == "__main__":
    main()
