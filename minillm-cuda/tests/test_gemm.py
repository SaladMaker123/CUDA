import argparse
import torch

from minillm.extension import gemm_v0


VERSIONS = {
    "v0": gemm_v0,
}


# Qwen2.5 Linear Shapes: (N, K)
QWEN_SHAPES = [
    (128, 896),
    (896, 896),
    (4864, 896),
    (896, 4864),
]

TOKEN_COUNTS = [
    1, 16, 32, 37, 64,
    128, 256, 512, 1024,
]

MODEL_CASES = [
    (M, N, K)
    for M in TOKEN_COUNTS
    for N, K in QWEN_SHAPES
]

# LM Head
MODEL_CASES += [
    (1, 151936, 896),
    (37, 151936, 896),
    (128, 151936, 896),
]

# Boundary Cases
BOUNDARY_CASES = [
    (1, 1, 1),
    (7, 9, 15),
    (15, 17, 31),
    (16, 16, 16),
    (17, 19, 33),
    (31, 63, 31),
    (32, 64, 32),
    (33, 65, 33),
    (63, 127, 63),
    (64, 128, 64),
    (65, 129, 65),
    (127, 127, 127),
    (128, 128, 128),
    (129, 129, 129),
    (129, 131, 65),
    (255, 257, 257),
    (256, 256, 256),
    (257, 255, 255),
    (32, 128, 897),
    (37, 513, 896),
    (128, 128, 32),
    (128, 128, 64),
    (128, 128, 96),
]

EMPTY_CASES = [
    (0, 128, 896),
    (37, 0, 896),
    (37, 128, 0),
    (0, 0, 0),
]

SANITIZER_CASES = [
    (128, 128, 32),
    (128, 128, 96),
    (129, 131, 65),
    (37, 128, 896),
    (37, 513, 896),
    (17, 19, 33),
    (1, 1, 1),
]


def make_tensor(shape):
    return torch.randn(
        shape,
        device="cuda",
        dtype=torch.float16,
    ) * 0.2


def reference(X, W):
    return (
        X.float() @ W.float().T
    ).half()


def check_output(Y, ref):

    assert Y.shape == ref.shape
    assert Y.dtype == torch.float16
    assert Y.device == ref.device
    assert Y.is_contiguous()

    torch.testing.assert_close(
        Y,
        ref,
        atol=1e-2,
        rtol=5e-3,
    )

    if Y.numel() == 0:
        return 0.0

    return (
        Y.float() - ref.float()
    ).abs().max().item()


def test_shape(fn, M, N, K):

    X = make_tensor((M, K))
    W = make_tensor((N, K))

    Y = fn(X, W)
    ref = reference(X, W)

    torch.cuda.synchronize()

    error = check_output(Y, ref)

    print(
        f"M={M:5d} "
        f"N={N:7d} "
        f"K={K:5d} "
        f"MaxError={error:.8f} PASS"
    )


def test_mapping(fn):

    M, N, K = 129, 131, 65

    X = torch.zeros(
        (M, K),
        device="cuda",
        dtype=torch.float16,
    )

    rows = torch.arange(
        M,
        device="cuda",
    )

    cols = rows % K

    X[rows, cols] = 1

    W = (
        torch.arange(
            N * K,
            device="cuda",
        ).reshape(N, K) % 31 - 15
    ).half() / 16

    Y = fn(X, W)

    ref = W[:, cols].T.contiguous()

    torch.cuda.synchronize()

    torch.testing.assert_close(
        Y,
        ref,
        atol=0,
        rtol=0,
    )

    print("Exact element mapping: PASS")


def make_misaligned_tensor(rows, cols):

    storage = torch.empty(
        rows * cols + 1,
        device="cuda",
        dtype=torch.float16,
    )

    tensor = storage[1:].view(
        rows, cols
    )

    tensor.normal_(0.0, 0.2)

    assert tensor.is_contiguous()
    assert tensor.data_ptr() % 16 != 0

    return tensor


def test_alignment(fn):

    M, N, K = 37, 129, 128

    for offset_x, offset_w in [
        (True, False),
        (False, True),
        (True, True),
    ]:

        X = (
            make_misaligned_tensor(M, K)
            if offset_x
            else make_tensor((M, K))
        )

        W = (
            make_misaligned_tensor(N, K)
            if offset_w
            else make_tensor((N, K))
        )

        Y = fn(X, W)
        ref = reference(X, W)

        torch.cuda.synchronize()

        check_output(Y, ref)

        print(
            f"Misaligned X={offset_x}, "
            f"W={offset_w}: PASS"
        )


def test_stream(fn):

    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):

        X = make_tensor((37, 896))
        W = make_tensor((128, 896))

        Y = fn(X, W)
        ref = reference(X, W)

        check_output(Y, ref)

    stream.synchronize()

    print("Non-default CUDA Stream: PASS")


def test_invalid_inputs(fn):

    X = make_tensor((32, 64))
    W = make_tensor((128, 64))

    cases = [
        (
            "CPU input",
            X.cpu(),
            W,
        ),
        (
            "FP32 input",
            X.float(),
            W,
        ),
        (
            "FP32 weight",
            X,
            W.float(),
        ),
        (
            "Invalid X dimension",
            X.flatten(),
            W,
        ),
        (
            "Invalid W dimension",
            X,
            W.flatten(),
        ),
        (
            "K mismatch",
            X,
            W[:, :32].contiguous(),
        ),
        (
            "Non-contiguous X",
            make_tensor((64, 32)).T,
            W,
        ),
        (
            "Non-contiguous W",
            X,
            make_tensor((64, 128)).T,
        ),
    ]

    for name, x, w in cases:

        try:
            fn(x, w)

        except RuntimeError:
            print(f"{name}: PASS")

        else:
            raise AssertionError(
                f"{name}: expected RuntimeError"
            )


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=list(VERSIONS),
        default="v0",
    )

    parser.add_argument(
        "--sanitizer",
        action="store_true",
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    fn = VERSIONS[args.version]

    print("========== GEMM Correctness ==========")
    print("GPU:", torch.cuda.get_device_name())
    print("Version:", args.version)
    print("Input: FP16")
    print("Accumulation: FP32")
    print("Output: FP16\n")

    if args.sanitizer:
        cases = SANITIZER_CASES
    else:
        cases = (
            MODEL_CASES
            + BOUNDARY_CASES
            + EMPTY_CASES
        )

    passed = 0

    for M, N, K in cases:

        test_shape(fn, M, N, K)

        passed += 1

    print("\n========== Special Cases ==========")

    test_mapping(fn)
    test_alignment(fn)
    test_stream(fn)
    test_invalid_inputs(fn)

    print(
        f"\nShape tests: "
        f"{passed}/{len(cases)} PASS"
    )

    print("Special tests: ALL PASS")
    print("[PASS] All GEMM tests passed")


if __name__ == "__main__":
    main()