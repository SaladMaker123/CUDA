import argparse
import statistics
import torch

from minillm.extension import softmax_v0, softmax_v1, softmax_v2, softmax_v3, softmax_v4, softmax_v5, softmax_v6, softmax_v7, softmax_final
from minillm.softmax_reference import softmax_oneflow


VERSIONS = {
    "v0": softmax_v0,
    "v1": softmax_v1,
    "v2": softmax_v2,
    "v3": softmax_v3,
    "v4": softmax_v4,
    "v5": softmax_v5,
    "v6": softmax_v6,
    "v7": softmax_v7,
    "final": softmax_final,
}

CASES = [
    # Decode
    (14, 37),
    (14, 128),
    (14, 512),
    (14, 1024),
    (14, 4096),
    (14, 32768),

    # Prefill
    (518, 37),
    (1792, 128),
    (7168, 512),
    (28672, 2048),

    # Throughput
    (49152, 1024),
]


def benchmark(fn, X, warmup=20, iterations=100):
    for _ in range(warmup):
        fn(X)

    torch.cuda.synchronize()

    times = []

    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(iterations):
            fn(X)

        end.record()
        end.synchronize()

        elapsed = start.elapsed_time(end)
        times.append(elapsed * 1000 / iterations)

    return statistics.median(times)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=list(VERSIONS),
        default="v0",
    )

    args = parser.parse_args()
    fn = VERSIONS[args.version]

    torch.manual_seed(42)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Dtype: FP16")
    print("Version:", args.version.upper())
    print("Time unit: us")
    print()

    print(
        f"{'M':>8} {'N':>8} "
        f"{'PyTorch':>12} {'OneFlow':>12} "
        f"{args.version.upper():>12} "
        f"{'vs Torch':>12} {'vs OF':>12} "
        f"{'OF %':>10}"
    )

    print("-" * 94)

    for M, N in CASES:
        X = torch.randn(
            M, N,
            device="cuda",
            dtype=torch.float16,
        )

        tTorch = benchmark(
            lambda x: torch.softmax(x, dim=-1),
            X,
        )

        tOneFlow = benchmark(softmax_oneflow, X)
        tCustom = benchmark(fn, X)

        speedupTorch = tTorch / tCustom
        speedupOneFlow = tOneFlow / tCustom
        percent = speedupOneFlow * 100

        print(
            f"{M:8d} {N:8d} "
            f"{tTorch:12.3f} "
            f"{tOneFlow:12.3f} "
            f"{tCustom:12.3f} "
            f"{speedupTorch:11.3f}x "
            f"{speedupOneFlow:11.3f}x "
            f"{percent:9.2f}%"
        )


if __name__ == "__main__":
    main()
