import torch
from minillm.extension import gemv_final

torch.manual_seed(42)

def inputs(N, K, wOffset=0, xOffset=0):
    W = torch.randn(
        N * K + wOffset,
        device="cuda",
        dtype=torch.float16
    )[wOffset:].view(N, K)

    X = torch.randn(
        K + xOffset,
        device="cuda",
        dtype=torch.float16
    )[xOffset:]

    return W, X

def check(W, X):
    Y = gemv_final(W, X)
    ref = (W.double() @ X.double()).half()

    torch.testing.assert_close(
        Y, ref, rtol=1e-3, atol=2e-3
    )

count = 0

# 1. Shape dispatch boundaries
SHAPES = [
    (63, 8192),
    (64, 8192),
    (65, 8192),
    (32, 8191),
    (32, 8193),
    (255, 896),
    (256, 896),
    (257, 896),
    (2047, 896),
    (2048, 896),
    (2049, 896),
    (32767, 64),
    (32768, 64),
    (32769, 64),
    (896, 1023),
    (896, 1024),
    (896, 1025),
    (2048, 8192),
    (2048, 8193),
]

for N, K in SHAPES:
    W, X = inputs(N, K)
    check(W, X)
    count += 1

    print(f"[PASS] N={N}, K={K}")

# 2. K dimension alignment fallback
for K in (1032, 1036, 1034, 1033):
    W, X = inputs(17, K)
    check(W, X)
    count += 1

    print(f"[PASS] K alignment: K={K}")

# 3. Pointer alignment fallback
for offset in (0, 1, 2, 4):
    for wOffset, xOffset in (
        (offset, 0),
        (0, offset),
        (offset, offset),
    ):
        W, X = inputs(17, 1032, wOffset, xOffset)
        check(W, X)
        count += 1

        print(
            f"[PASS] W offset={wOffset}, "
            f"X offset={xOffset}"
        )

torch.cuda.synchronize()

print(f"\nFinal extended tests: {count}/35 passed.")
