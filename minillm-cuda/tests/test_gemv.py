import argparse

import torch

from benchmarks.gemv_common import (
    VERSIONS,
    REFERENCES,
    CASES,
    configure,
    make_inputs,
)


ATOL = 2e-3
RTOL = 2e-3


SMALL_CASES = [
    (1, 1),
    (1, 7),
    (7, 1),
    (31, 31),
    (32, 32),
    (33, 33),
    (127, 63),
    (255, 127),
    (256, 128),
    (257, 129),
    (513, 511),
    (896, 897),
]


def reference(W, X):
    return torch.mv(
        W.double(),
        X.double(),
    ).half()


def check(fn, W, X, ref):
    Y = fn(W, X)

    torch.cuda.synchronize()

    assert Y.shape == (W.size(0),)
    assert Y.dtype == torch.float16
    assert Y.device == W.device

    torch.testing.assert_close(
        Y, ref,
        atol=ATOL,
        rtol=RTOL,
        equal_nan=True,
    )

    return Y


def expect_error(fn, W, X):
    try:
        fn(W, X)

    except RuntimeError:
        return

    raise AssertionError(
        "Invalid input was not rejected"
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
        "--small",
        action="store_true",
    )

    args = parser.parse_args()

    configure()

    fn = VERSIONS[args.version]

    counts = {
        "Shapes": 0,
        "Alignment": 0,
        "Special": 0,
        "Empty": 0,
        "Invalid": 0,
    }

    print(f"\n========== GEMV {args.version.upper()} ==========")

    # 1. Shape correctness
    shapes = SMALL_CASES

    if not args.small:
        shapes = shapes + CASES

    for N, K in shapes:
        W, X = make_inputs(N, K)

        ref = reference(W, X)

        Y = check(fn, W, X, ref)

        for ref_fn in REFERENCES.values():
            check(ref_fn, W, X, ref)

        error = (
            Y.float() - ref.float()
        ).abs().max().item()

        counts["Shapes"] += 1

        print(
            f"[PASS] N={N:7d}, K={K:5d}, "
            f"max_abs_error={error:.6e}"
        )

        del W, X, ref, Y


    # 2. Unaligned contiguous inputs
    for offset in [1, 2, 4]:

        N, K = 33, 128

        W = torch.randn(
            N * K + offset,
            device="cuda",
            dtype=torch.float16,
        )[offset:].view(N, K)

        X = torch.randn(
            K + offset,
            device="cuda",
            dtype=torch.float16,
        )[offset:]

        W.mul_(K ** -0.5)

        check(fn, W, X, reference(W, X))

        counts["Alignment"] += 1


    # 3. Special finite values
    for mode in ["zero_w", "zero_x", "ones", "cancel"]:

        N, K = 33, 128

        W, X = make_inputs(N, K)

        if mode == "zero_w":
            W.zero_()

        elif mode == "zero_x":
            X.zero_()

        elif mode == "ones":
            W.fill_(1)
            X.fill_(1)

        else:
            W.fill_(1)
            X.fill_(1)
            X[1::2] = -1

        check(fn, W, X, reference(W, X))

        counts["Special"] += 1


    # 4. Empty tensors
    for N, K in [(0, 128), (128, 0), (0, 0)]:

        W, X = make_inputs(N, K)

        ref = torch.zeros(
            N,
            device="cuda",
            dtype=torch.float16,
        )

        check(fn, W, X, ref)

        counts["Empty"] += 1


    # 5. Invalid inputs
    W, X = make_inputs(32, 64)

    invalid_cases = [
        (W.cpu(), X),
        (W, X.cpu()),
        (W.float(), X),
        (W, X.float()),
        (W.flatten(), X),
        (W, X.unsqueeze(0)),
        (W, X[:-1]),
        (W.t(), X),
        (W, torch.randn(
            128,
            device="cuda",
            dtype=torch.float16,
        )[::2]),
    ]

    for bad_W, bad_X in invalid_cases:

        expect_error(fn, bad_W, bad_X)

        counts["Invalid"] += 1


    print("\n========== Summary ==========")

    for name, count in counts.items():
        print(f"{name:12s}: {count}/{count}")

    total = sum(counts.values())

    print(f"Total: {total}/{total}")
    print(f"{args.version.upper()}: All tests passed.")


if __name__ == "__main__":
    main()
