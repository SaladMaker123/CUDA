import argparse
import torch

from minillm.extension import (
    get_extension,
    softmax_v0,
    softmax_v1,
    softmax_v2,
    softmax_v3,
    softmax_v4,
    softmax_v5,
    softmax_v6,
    softmax_v7,
    softmax_final,
)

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

ATOL = 1e-5
RTOL = 1e-3


def make_inputs(M, N):
    return torch.randn(
        M, N,
        device="cuda",
        dtype=torch.float16,
    )


def check(fn, X):
    Y = fn(X)
    YRef = torch.softmax(X, dim=-1)

    assert Y.shape == X.shape
    assert Y.dtype == X.dtype
    assert Y.device == X.device

    torch.testing.assert_close(
        Y,
        YRef,
        atol=ATOL,
        rtol=RTOL,
        equal_nan=True,
    )

    if Y.numel() == 0:
        return

    finiteRows = torch.isfinite(YRef).all(dim=-1)
    rowSum = Y[finiteRows].float().sum(dim=-1)

    torch.testing.assert_close(
        rowSum,
        torch.ones_like(rowSum),
        atol=1e-3,
        rtol=0,
    )


def test_shapes(fn):
    cases = [
        (1, 1),
        (1, 7),
        (4, 16),
        (4, 32),
        (4, 63),
        (4, 128),
        (4, 255),
        (4, 256),
        (4, 257),
        (4, 511),
        (4, 512),
        (4, 1024),
        (14, 37),
        (14, 4096),
        (14, 32768),
        (518, 37),
        (1792, 128),
        (7168, 512),
    ]

    for M, N in cases:
        X = make_inputs(M, N)
        check(fn, X)
        print(f"[PASS] Shape: M={M}, N={N}")

    # Unaligned but contiguous FP16 input
    X = torch.randn(
        4 * 128 + 1,
        device="cuda",
        dtype=torch.float16,
    )[1:].view(4, 128)

    assert X.is_contiguous()
    assert X.data_ptr() % 4 != 0

    check(fn, X)

    print("[PASS] Unaligned input")

    return len(cases) + 1


def test_special_values(fn):
    cases = {
        "all_negative": [
            -1, -2, -3, -4
        ],
        "large_positive": [
            1000, 1001, 1002, 1003
        ],
        "large_negative": [
            -1000, -1001, -1002, -1003
        ],
        "large_range": [
            -65504, -100, 100, 65504
        ],
        "same_values": [
            5, 5, 5, 5
        ],
        "masked": [
            1, 2, float("-inf"), float("-inf")
        ],
        "all_negative_inf": [
            float("-inf")
        ] * 4,
        "positive_inf": [
            1, 2, float("inf"), 4
        ],
        "nan": [
            1, 2, float("nan"), 4
        ],
    }

    for name, values in cases.items():
        X = torch.tensor(
            [values],
            device="cuda",
            dtype=torch.float16,
        )

        check(fn, X)
        print(f"[PASS] Special: {name}")

    return len(cases)


def test_empty(fn):
    cases = [
        (0, 128),
        (4, 0),
        (0, 0),
    ]

    for M, N in cases:
        X = make_inputs(M, N)
        check(fn, X)
        print(f"[PASS] Empty: M={M}, N={N}")

    return len(cases)


def test_invalid_inputs(fn):
    cases = {
        "cpu": torch.zeros(
            4, 128,
            dtype=torch.float16,
        ),
        "fp32": torch.zeros(
            4, 128,
            device="cuda",
            dtype=torch.float32,
        ),
        "1d": make_inputs(4, 128).flatten(),
        "non_contiguous": make_inputs(4, 128).T,
    }

    for name, X in cases.items():
        try:
            fn(X)
        except RuntimeError:
            print(f"[PASS] Invalid: {name}")
        else:
            raise AssertionError(
                f"Invalid input accepted: {name}"
            )

    return len(cases)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=["all", *VERSIONS],
        default="all",
    )

    args = parser.parse_args()

    torch.manual_seed(42)
    get_extension()

    versions = (
        VERSIONS
        if args.version == "all"
        else {args.version: VERSIONS[args.version]}
    )

    for name, fn in versions.items():
        print(f"\n========== {name.upper()} ==========")

        shapes = test_shapes(fn)
        special = test_special_values(fn)
        empty = test_empty(fn)
        invalid = test_invalid_inputs(fn)

        torch.cuda.synchronize()

        total = shapes + special + empty + invalid

        print("\n========== Summary ==========")
        print(f"Shapes:  {shapes}/19")
        print(f"Special: {special}/9")
        print(f"Empty:   {empty}/3")
        print(f"Invalid: {invalid}/4")
        print(f"Total:   {total}/35")

        assert total == 35

        print(f"{name.upper()}: All tests passed.")


if __name__ == "__main__":
    main()
