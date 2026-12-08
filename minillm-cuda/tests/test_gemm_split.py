import torch

from minillm.extension import gemm_split_tune


CONFIGS = [27, 28, 30]

SPLITS = [1, 2, 4, 8, 16]

MODEL_CASES = [
    (M, N, K)
    for M in [16, 37, 64, 128]
    for N, K in [
        (128, 896),
        (896, 896),
        (896, 4864),
    ]
]

BOUNDARY_CASES = [
    (1, 1, 1),
    (17, 33, 63),
    (33, 65, 65),
    (37, 129, 127),
    (37, 129, 129),
]

EMPTY_CASES = [
    (0, 128, 896),
    (37, 0, 896),
    (37, 128, 0),
]


def make_tensor(rows, cols):

    return torch.randn(
        (rows, cols),
        device="cuda",
        dtype=torch.float16,
    ).mul_(0.2)


def make_misaligned_tensor(rows, cols):

    storage = torch.randn(
        rows * cols + 1,
        device="cuda",
        dtype=torch.float16,
    ).mul_(0.2)

    X = storage[1:].view(rows, cols)

    assert X.is_contiguous()

    assert X.data_ptr() % 16 != 0

    return X


def reference(X, W):

    return (
        X.float() @ W.float().T
    ).half()


def check_output(Y, expected):

    assert Y.shape == expected.shape

    assert Y.dtype == torch.float16

    torch.testing.assert_close(
        Y,
        expected,
        atol=1e-2,
        rtol=5e-3,
    )

    if Y.numel() == 0:
        return 0.0

    return (
        Y.float() - expected.float()
    ).abs().max().item()


def test_mapping(config, split):

    X = torch.zeros(
        (37, 129),
        device="cuda",
        dtype=torch.float16,
    )

    rows = torch.arange(37, device="cuda")

    cols = (rows * 17) % 129

    X[rows, cols] = 1.0

    W = make_tensor(131, 129)

    expected = W[:, cols].T.contiguous()

    Y = gemm_split_tune(
        X, W, config, split
    )

    torch.testing.assert_close(
        Y,
        expected,
        atol=0,
        rtol=0,
    )


def test_stream(config, split):

    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):

        X = make_tensor(37, 896)

        W = make_tensor(129, 896)

        Y = gemm_split_tune(
            X, W, config, split
        )

        expected = reference(X, W)

        check_output(Y, expected)

    stream.synchronize()


@torch.inference_mode()
def main():

    torch.manual_seed(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cuda.matmul.\
        allow_fp16_reduced_precision_reduction = False

    cases = (
        MODEL_CASES +
        BOUNDARY_CASES +
        EMPTY_CASES
    )

    inputs = []

    for M, N, K in cases:

        X = make_tensor(M, K)

        W = make_tensor(N, K)

        inputs.append((
            X,
            W,
            reference(X, W),
        ))

    # Misaligned input addresses
    X = make_misaligned_tensor(37, 896)

    W = make_misaligned_tensor(129, 896)

    inputs.append((
        X,
        W,
        reference(X, W),
    ))

    passed = 0

    for config in CONFIGS:

        for split in SPLITS:

            max_error = 0.0

            for X, W, expected in inputs:

                Y = gemm_split_tune(
                    X, W, config, split
                )

                error = check_output(
                    Y, expected
                )

                max_error = max(
                    max_error, error
                )

                passed += 1

            test_mapping(config, split)

            passed += 1

            test_stream(config, split)

            passed += 1

            print(
                f"Config={config:2d} "
                f"Split-K={split:2d} "
                f"MaxError={max_error:.8f} "
                f"PASS",
                flush=True,
            )

    total = (
        len(CONFIGS) *
        len(SPLITS) *
        (len(inputs) + 2)
    )

    print(f"\nResult: {passed}/{total} PASS")

    assert passed == total

    print("[PASS] All Split-K tests verified")


if __name__ == "__main__":
    main()
