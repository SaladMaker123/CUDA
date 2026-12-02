import argparse

import torch
import flashinfer

from flashinfer.rope import apply_rope_with_cos_sin_cache

from minillm.extension import get_extension
from tests.test_rope import (
    VERSIONS,
    make_inputs,
    reference,
    max_error,
)


TOKEN_COUNTS = [
    1,
    37,
    128,
    512,
    2048,
    4096,
]


def check_case(fn, T, D):
    Hq = 14
    Hk = 2

    Q, K, Cos, Sin = make_inputs(
        T, Hq, Hk, D, torch.float16
    )

    # PyTorch FP16 reference
    QRef, KRef = reference(Q, K, Cos, Sin)

    # Custom CUDA operator
    QOut, KOut = fn(Q, K, Cos, Sin)

    # FlashInfer inputs
    positions = torch.arange(
        T,
        device="cuda",
        dtype=torch.int64,
    )

    query = Q.view(T, Hq * D)
    key = K.view(T, Hk * D)

    cache = torch.cat(
        (Cos.float(), Sin.float()),
        dim=-1,
    ).contiguous()

    # FlashInfer
    QFlash, KFlash = apply_rope_with_cos_sin_cache(
        positions,
        query,
        key,
        D,
        cache,
        is_neox=True,
    )

    QFlash = QFlash.view_as(Q)
    KFlash = KFlash.view_as(K)

    # FP32 computation reference for FlashInfer
    QRef32, KRef32 = reference(
        Q.float(),
        K.float(),
        Cos.float(),
        Sin.float(),
    )

    QRef32 = QRef32.half()
    KRef32 = KRef32.half()

    torch.cuda.synchronize()

    # Custom vs PyTorch
    torch.testing.assert_close(
        QOut, QRef, atol=0, rtol=0
    )

    torch.testing.assert_close(
        KOut, KRef, atol=0, rtol=0
    )

    # FlashInfer vs FP32 computation reference
    torch.testing.assert_close(
        QFlash, QRef32, atol=2e-3, rtol=2e-3
    )

    torch.testing.assert_close(
        KFlash, KRef32, atol=2e-3, rtol=2e-3
    )

    # Custom vs FlashInfer
    torch.testing.assert_close(
        QOut, QFlash, atol=3e-3, rtol=3e-3
    )

    torch.testing.assert_close(
        KOut, KFlash, atol=3e-3, rtol=3e-3
    )

    print(f"\nT={T}, Hq={Hq}, Hk={Hk}, D={D}")

    print(
        "Custom vs PyTorch:    "
        f"Q={max_error(QOut, QRef):.6e}  "
        f"K={max_error(KOut, KRef):.6e}"
    )

    print(
        "FlashInfer vs FP32:  "
        f"Q={max_error(QFlash, QRef32):.6e}  "
        f"K={max_error(KFlash, KRef32):.6e}"
    )

    print(
        "Custom vs FlashInfer:"
        f" Q={max_error(QOut, QFlash):.6e}  "
        f"K={max_error(KOut, KFlash):.6e}"
    )

    print("PASS")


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

    print("GPU:", torch.cuda.get_device_name(0))
    print("FlashInfer:", flashinfer.__version__)
    print("Version:", args.version)

    get_extension()

    fn = VERSIONS[args.version]

    passed = 0
    total = 0

    for D in [64, 128]:
        for T in TOKEN_COUNTS:
            total += 1

            try:
                check_case(fn, T, D)
                passed += 1

            except Exception as exc:
                print(f"T={T}, D={D} FAIL")
                print(exc)

    print("\n========== Test Summary ==========")
    print(f"Passed: {passed}/{total}")

    if passed != total:
        raise SystemExit("Some tests failed.")

    print("All FlashInfer comparison tests passed.")


if __name__ == "__main__":
    main()
