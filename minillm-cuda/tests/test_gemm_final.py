import csv
from pathlib import Path

import torch

from minillm.extension import (
    gemm_final,
    gemm_final_config,
    gemm_split_tune,
)

from tests.test_gemm_split import (
    make_tensor,
    make_misaligned_tensor,
    reference,
    check_output,
)


ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "operators/gemm/inference/results"


def load_dispatch():

    dispatch = {}

    with (RESULTS / "gemm_retest_dispatch.csv").open() as f:

        for row in csv.DictReader(f):

            shape = tuple(
                int(row[k])
                for k in ("M", "N", "K")
            )

            dispatch[shape] = (
                int(row["config_id"]), 1
            )

    with (RESULTS / "gemm_split_dispatch.csv").open() as f:

        for row in csv.DictReader(f):

            shape = tuple(
                int(row[k])
                for k in ("M", "N", "K")
            )

            dispatch[shape] = (
                int(row["selected_config"]),
                int(row["split_k"]),
            )

    assert len(dispatch) == 35

    return dispatch


def verify(X, W):

    Y = gemm_final(X, W)

    expected = reference(X, W)

    return check_output(Y, expected)


@torch.inference_mode()
def main():

    torch.manual_seed(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cuda.matmul.\
        allow_fp16_reduced_precision_reduction = False

    dispatch = load_dispatch()

    passed = 0

    # Exact measured shapes
    for (M, N, K), expected_config in sorted(
        dispatch.items()
    ):

        config = tuple(
            gemm_final_config(M, N, K)
        )

        assert config == expected_config

        X = make_tensor(M, K)
        W = make_tensor(N, K)

        error = verify(X, W)

        Y = gemm_final(X, W)

        expected = gemm_split_tune(
            X, W, *config
        )

        torch.testing.assert_close(
            Y, expected,
            atol=0,
            rtol=0,
        )

        passed += 1

        print(
            f"Shape={M}x{N}x{K} "
            f"Config={config[0]} "
            f"Split-K={config[1]} "
            f"MaxError={error:.8f} PASS",
            flush=True,
        )

        del X, W, Y, expected

    # Unmeasured M values
    nearest_cases = [
        (17, 128, 896),
        (38, 896, 896),
        (65, 896, 4864),
        (129, 896, 4864),
        (300, 4864, 896),
        (1000, 896, 896),
    ]

    for M, N, K in nearest_cases:

        measured_M = min(
            (
                m for m, n, k in dispatch
                if n == N and k == K
            ),
            key=lambda m: (abs(m - M), m),
        )

        expected_config = dispatch[
            (measured_M, N, K)
        ]

        config = tuple(
            gemm_final_config(M, N, K)
        )

        assert config == expected_config

        verify(
            make_tensor(M, K),
            make_tensor(N, K),
        )

        passed += 1

        print(
            f"Nearest M={M}x{N}x{K} PASS"
        )

    # Fallback and boundary cases
    fallback_cases = [
        (1, 1, 1),
        (17, 33, 65),
        (37, 129, 513),
        (65, 257, 129),
        (257, 511, 257),
        (129, 131, 1025),
    ]

    for M, N, K in fallback_cases:

        expected_id = (
            27 if M <= 16 else
            30 if M <= 64 else
            33 if M <= 256 else 0
        )

        assert tuple(
            gemm_final_config(M, N, K)
        ) == (expected_id, 1)

        verify(
            make_tensor(M, K),
            make_tensor(N, K),
        )

        passed += 1

    # Empty matrices
    for M, N, K in [
        (0, 128, 896),
        (37, 0, 896),
        (37, 128, 0),
    ]:

        verify(
            make_tensor(M, K),
            make_tensor(N, K),
        )

        passed += 1

    # Misaligned Split-K input
    verify(
        make_misaligned_tensor(37, 896),
        make_misaligned_tensor(128, 896),
    )

    passed += 1

    # Exact element mapping
    X = torch.zeros(
        (37, 896),
        device="cuda",
        dtype=torch.float16,
    )

    rows = torch.arange(37, device="cuda")
    cols = (rows * 23) % 896

    X[rows, cols] = 1.0

    W = make_tensor(128, 896)

    torch.testing.assert_close(
        gemm_final(X, W),
        W[:, cols].T.contiguous(),
        atol=0,
        rtol=0,
    )

    passed += 1

    # Non-default CUDA Stream
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):

        verify(
            make_tensor(37, 4864),
            make_tensor(896, 4864),
        )

    stream.synchronize()

    passed += 1

    # Invalid input
    invalid_cases = [
        (
            make_tensor(16, 32).float(),
            make_tensor(32, 32),
        ),
        (
            make_tensor(16, 32),
            make_tensor(32, 33),
        ),
        (
            make_tensor(16, 32).cpu(),
            make_tensor(32, 32),
        ),
        (
            make_tensor(16, 32).T,
            make_tensor(32, 16),
        ),
        (
            make_tensor(16, 32).unsqueeze(0),
            make_tensor(32, 32),
        ),
    ]

    for X, W in invalid_cases:

        try:
            gemm_final(X, W)
        except RuntimeError:
            passed += 1
        else:
            raise AssertionError(
                "Invalid input was accepted"
            )

    torch.cuda.synchronize()

    assert passed == 58

    print(f"\nResult: {passed}/58 PASS")
    print("[PASS] Final GEMM verified")


if __name__ == "__main__":
    main()
