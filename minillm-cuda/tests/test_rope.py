import argparse

import torch

from minillm.extension import get_extension, rope_v0, rope_v1, rope_v2, rope_v3, rope_v3_b32, rope_v4, rope_v5


from minillm.extension import rope_final


VERSIONS = {
    "v0": rope_v0,
    "v1": rope_v1,
    "v2": rope_v2,
    "v3": rope_v3,
    "v3_b32": rope_v3_b32,
    "v4": rope_v4,
    "v5": rope_v5,
    "final": rope_final,
}


# T, Hq, Hk, D
SHAPES = [
    (1, 14, 2, 64),
    (37, 14, 2, 64),
    (128, 14, 2, 64),
    (512, 14, 2, 64),
    (2048, 14, 2, 64),
    (4096, 14, 2, 64),

    (1, 14, 2, 128),
    (128, 14, 2, 128),

    (3, 3, 1, 10),
    (7, 8, 2, 80),
    (1, 1, 1, 2),

    (0, 14, 2, 64),
]


# PyTorch reference
def rotate_half(X):
    halfD = X.size(-1) // 2

    x0 = X[..., :halfD]
    x1 = X[..., halfD:]

    return torch.cat((-x1, x0), dim=-1)


def reference(Q, K, Cos, Sin):
    Cos = torch.cat((Cos, Cos), dim=-1)
    Sin = torch.cat((Sin, Sin), dim=-1)

    Cos = Cos.unsqueeze(1)
    Sin = Sin.unsqueeze(1)

    QRef = Q * Cos + rotate_half(Q) * Sin
    KRef = K * Cos + rotate_half(K) * Sin

    return QRef, KRef


# Generate input tensors
def make_inputs(T, Hq, Hk, D, dtype):
    Q = torch.randn(
        T, Hq, D,
        device="cuda",
        dtype=dtype,
    )

    K = torch.randn(
        T, Hk, D,
        device="cuda",
        dtype=dtype,
    )

    positions = torch.arange(
        T,
        device="cuda",
        dtype=torch.float32,
    )

    invFreq = 1.0 / (
        1000000.0 ** (
            torch.arange(
                0, D, 2,
                device="cuda",
                dtype=torch.float32,
            ) / D
        )
    )

    theta = positions[:, None] * invFreq[None, :]

    Cos = theta.cos().to(dtype).contiguous()
    Sin = theta.sin().to(dtype).contiguous()

    return Q, K, Cos, Sin


# Maximum absolute error
def max_error(actual, expected):
    if actual.numel() == 0:
        return 0.0

    return (
        actual.float() - expected.float()
    ).abs().max().item()


# Check one test case
def check_case(fn, Q, K, Cos, Sin, name):
    try:
        QRef, KRef = reference(Q, K, Cos, Sin)

        QOut, KOut = fn(Q, K, Cos, Sin)

        torch.cuda.synchronize()

        qError = max_error(QOut, QRef)
        kError = max_error(KOut, KRef)

        torch.testing.assert_close(
            QOut,
            QRef,
            atol=0,
            rtol=0,
        )

        torch.testing.assert_close(
            KOut,
            KRef,
            atol=0,
            rtol=0,
        )

        print(
            f"{name:<34} "
            f"Q error: {qError:.6e}  "
            f"K error: {kError:.6e}  PASS"
        )

        return True

    except Exception as exc:
        print(f"{name:<34} FAIL")
        print(exc)

        return False


# Test one dtype
def test_dtype(fn, dtype):
    print(f"\n========== {dtype} ==========")

    passed = 0
    total = 0

    for T, Hq, Hk, D in SHAPES:
        Q, K, Cos, Sin = make_inputs(
            T, Hq, Hk, D, dtype
        )

        name = f"T={T}, Hq={Hq}, Hk={Hk}, D={D}"

        passed += check_case(
            fn, Q, K, Cos, Sin, name
        )

        total += 1

    # Special case: 0 degree rotation
    Q, K, Cos, Sin = make_inputs(
        3, 14, 2, 64, dtype
    )

    Cos.fill_(1)
    Sin.zero_()

    passed += check_case(
        fn, Q, K, Cos, Sin,
        "Zero degree rotation"
    )

    total += 1

    # Special case: 90 degree rotation
    Cos.zero_()
    Sin.fill_(1)

    passed += check_case(
        fn, Q, K, Cos, Sin,
        "90 degree rotation"
    )

    total += 1

    return passed, total


# Invalid input tests
def test_invalid_inputs(fn):
    print("\n========== Invalid Inputs ==========")

    Q, K, Cos, Sin = make_inputs(
        3, 14, 2, 64, torch.float16
    )

    cases = [
        (
            "CPU input",
            (Q.cpu(), K, Cos, Sin),
            "CUDA tensors",
        ),
        (
            "Dtype mismatch",
            (Q, K.float(), Cos, Sin),
            "same dtype",
        ),
        (
            "Invalid Q dimension",
            (Q.reshape(3, -1), K, Cos, Sin),
            "shape [T, H, D]",
        ),
        (
            "Invalid K shape",
            (Q, K[:2], Cos, Sin),
            "matching T and D",
        ),
        (
            "Invalid Cos shape",
            (Q, K, Cos[:, :16], Sin),
            "Invalid Cos shape",
        ),
        (
            "Invalid Sin shape",
            (Q, K, Cos, Sin[:, :16]),
            "same shape",
        ),
        (
            "Non-contiguous Q",
            (
                Q.transpose(1, 2).contiguous()
                 .transpose(1, 2),
                K, Cos, Sin
            ),
            "contiguous",
        ),
        (
            "Odd head dimension",
            (
                Q[..., :63].contiguous(),
                K[..., :63].contiguous(),
                Cos,
                Sin,
            ),
            "positive and even",
        ),
    ]

    passed = 0

    for name, inputs, expected_error in cases:
        try:
            fn(*inputs)

        except RuntimeError as exc:
            if expected_error in str(exc):
                print(f"{name:<34} PASS")
                passed += 1
            else:
                print(f"{name:<34} FAIL")
                print(exc)

        else:
            print(f"{name:<34} FAIL: No exception raised")

    return passed, len(cases)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        choices=VERSIONS.keys(),
        default="v0",
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    get_extension()

    fn = VERSIONS[args.version]

    passed = 0
    total = 0

    for dtype in [torch.float16, torch.float32]:
        p, t = test_dtype(fn, dtype)

        passed += p
        total += t

    p, t = test_invalid_inputs(fn)

    passed += p
    total += t

    print("\n========== Test Summary ==========")
    print(f"Version: {args.version}")
    print(f"Passed: {passed}/{total}")

    if passed != total:
        raise SystemExit("Some tests failed.")

    print("All tests passed.")


if __name__ == "__main__":
    main()
