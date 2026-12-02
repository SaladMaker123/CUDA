import argparse

import torch
import torch.nn.functional as F

from minillm.extension import get_extension, swiglu_v0, swiglu_v1, swiglu_v2, swiglu_v3, swiglu_v4, swiglu_v5, swiglu


VERSIONS = {
    "v0": swiglu_v0,
    "v1": swiglu_v1,
    "v2": swiglu_v2,
    "v3": swiglu_v3,
    "v4": swiglu_v4,
    "v5": swiglu_v5,
    "final": swiglu,
}

SHAPES = [
    (1, 4864),
    (37, 4864),
    (128, 4864),
    (512, 4864),
    (2048, 4864),
    (4096, 4864),

    (1, 4096),
    (128, 4096),
    (1, 8192),
    (128, 8192),

    (2, 17),
    (3, 1000),
    (1, 1),
    (4864,),
    (1, 37, 4864),
    (2, 37, 4864),
    (0, 4864),
    (),
]


def reference(G, U):
    return F.silu(G) * U


def check_case(fn, G, U, name, atol, rtol):
    try:
        expected = reference(G, U)
        actual = fn(G, U)

        torch.cuda.synchronize()

        torch.testing.assert_close(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
        )

        if actual.numel() == 0:
            error = 0.0
        else:
            error = (
                actual.float() - expected.float()
            ).abs().max().item()

        print(f"{name:<30} Max error: {error:.6e}  PASS")
        return True, error

    except Exception as exc:
        print(f"{name:<30} FAIL")
        print(exc)
        return False, float("inf")


def test_dtype(fn, dtype):
    if dtype == torch.float16:
        atol = 2e-3
        rtol = 2e-3
    else:
        atol = 1e-5
        rtol = 1e-5

    print(f"\n========== {dtype} ==========")

    passed = 0
    total = 0
    max_error = 0.0

    def run(G, U, name):
        nonlocal passed, total, max_error

        ok, error = check_case(
            fn, G, U, name, atol, rtol
        )

        passed += int(ok)
        total += 1
        max_error = max(max_error, error)

    # 1. Standard shapes
    for shape in SHAPES:
        G = torch.randn(
            shape, device="cuda", dtype=dtype
        )
        U = torch.randn(
            shape, device="cuda", dtype=dtype
        )

        run(G, U, f"Shape {shape}")

    del G, U

    # 2. Zero input
    G = torch.zeros(
        (37, 4864), device="cuda", dtype=dtype
    )
    U = torch.randn_like(G)
    run(G, U, "Zero input")

    # 3. Small input
    G = torch.randn_like(G) * 1e-3
    U = torch.randn_like(U) * 1e-3
    run(G, U, "Small input")

    # 4. Large input
    G = torch.randn_like(G) * 20.0
    U = torch.randn_like(U) * 20.0
    run(G, U, "Large input")

    # 5. Misaligned tensors
    M, N = 37, 4864
    count = M * N

    G = torch.randn(
        count + 1, device="cuda", dtype=dtype
    )[1:].view(M, N)

    U = torch.randn(
        count + 1, device="cuda", dtype=dtype
    )[1:].view(M, N)

    run(G, U, "Misaligned tensors")

    # 6. Non-default CUDA stream
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        G = torch.randn(
            (37, 4864), device="cuda", dtype=dtype
        )
        U = torch.randn_like(G)

        run(G, U, "Non-default CUDA stream")

    stream.synchronize()

    print(f"\nMaximum absolute error: {max_error:.6e}")

    return passed, total


def test_invalid_inputs(fn):
    print("\n========== Invalid Inputs ==========")

    G = torch.randn(
        (2, 4864), device="cuda", dtype=torch.float16
    )
    U = torch.randn_like(G)

    cases = [
        (
            "CPU gate",
            G.cpu(),
            U,
            "G must be a CUDA tensor",
        ),
        (
            "CPU up",
            G,
            U.cpu(),
            "U must be a CUDA tensor",
        ),
        (
            "Unsupported dtype",
            G.to(torch.int32),
            U.to(torch.int32),
            "G must be FP16 or FP32",
        ),
        (
            "Different dtype",
            G,
            U.float(),
            "G and U must have the same dtype",
        ),
        (
            "Different shape",
            G,
            U.reshape(1, -1),
            "G and U must have the same shape",
        ),
        (
            "Non-contiguous gate",
            G.t(),
            U.t().contiguous(),
            "G must be contiguous",
        ),
        (
            "Non-contiguous up",
            G.t().contiguous(),
            U.t(),
            "U must be contiguous",
        ),
    ]

    passed = 0

    for name, gate, up, expected_message in cases:
        try:
            fn(gate, up)

        except RuntimeError as exc:
            if expected_message in str(exc):
                print(f"{name:<30} PASS")
                passed += 1
            else:
                print(f"{name:<30} FAIL")
                print(exc)

        except Exception as exc:
            print(f"{name:<30} FAIL")
            print(exc)

        else:
            print(f"{name:<30} FAIL: No exception raised")

    return passed, len(cases)


def test_v5_parameters():
    print("\n========== V5 Parameter Tests ==========")

    passed = 0
    total = 0

    for dtype in [torch.float16, torch.float32]:
        if dtype == torch.float16:
            widths = [1, 2, 8]
            atol, rtol = 2e-3, 2e-3
        else:
            widths = [1, 4]
            atol, rtol = 1e-5, 1e-5

        for M, N in [(1, 4864), (512, 4864)]:
            G = torch.randn(
                (M, N), device="cuda", dtype=dtype
            )
            U = torch.randn_like(G)

            for block_size in [64, 128, 256, 512]:
                for width in widths:
                    fn = lambda G, U: swiglu_v5(
                        G, U, block_size, width
                    )

                    name = (
                        f"{dtype} M={M} "
                        f"B={block_size} V={width}"
                    )

                    ok, _ = check_case(
                        fn, G, U, name, atol, rtol
                    )

                    passed += int(ok)
                    total += 1

    return passed, total


def test_v5_invalid_parameters():
    print("\n========== V5 Invalid Parameters ==========")

    G = torch.randn(4864, device="cuda", dtype=torch.float16)
    U = torch.randn_like(G)

    G32 = G.float()
    U32 = U.float()

    cases = [
        ("Invalid block size", G, U, 96, 1,
         "Invalid block size"),

        ("Invalid FP16 width", G, U, 256, 4,
         "Invalid FP16 vector width"),

        ("Invalid FP32 width", G32, U32, 256, 8,
         "Invalid FP32 vector width"),

        ("Invalid half2 size", G[:-1], U[:-1], 256, 2,
         "Invalid half2 alignment or size"),

        ("Invalid uint4 size", G[:-2], U[:-2], 256, 8,
         "Invalid uint4 alignment or size"),

        ("Invalid float4 size", G32[:-1], U32[:-1], 256, 4,
         "Invalid float4 alignment or size"),

        ("Misaligned half2", G[1:-1], U[1:-1], 256, 2,
         "Invalid half2 alignment or size"),

        ("Misaligned uint4", G[1:-7], U[1:-7], 256, 8,
         "Invalid uint4 alignment or size"),

        ("Misaligned float4", G32[1:-3], U32[1:-3], 256, 4,
         "Invalid float4 alignment or size"),
    ]

    passed = 0

    for name, gate, up, block, width, expected in cases:
        try:
            swiglu_v5(gate, up, block, width)
        except RuntimeError as exc:
            if expected in str(exc):
                print(f"{name:<30} PASS")
                passed += 1
            else:
                print(f"{name:<30} FAIL: {exc}")
        else:
            print(f"{name:<30} FAIL: No exception raised")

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

    if args.version == "v5":
        p, t = test_v5_parameters()
        passed += p
        total += t

        p, t = test_v5_invalid_parameters()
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
