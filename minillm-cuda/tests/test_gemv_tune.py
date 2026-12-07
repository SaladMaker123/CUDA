import torch
from minillm.extension import gemv_tune

torch.manual_seed(42)

CONFIGS = []

for B in (64, 128, 256, 512):
    CONFIGS.append((B, 1, 0))

    for V in (1, 2, 4, 8):
        for R in (1, 2):
            CONFIGS.append((B, V, R))

assert len(CONFIGS) == 36

def inputs(N, K):
    W = torch.randn(N, K, device="cuda", dtype=torch.float16)
    X = torch.randn(K, device="cuda", dtype=torch.float16)
    return W, X

def check(W, X, config):
    Y = gemv_tune(W, X, *config)
    ref = (W.double() @ X.double()).half()

    torch.testing.assert_close(
        Y, ref, rtol=1e-3, atol=2e-3
    )

def expect_error(fn, message):
    try:
        fn()
    except RuntimeError as e:
        assert message in str(e), str(e)
    else:
        raise AssertionError("Expected RuntimeError")

count = 0

for B, V, R in CONFIGS:
    config = (B, V, R)

    # 1. Aligned shapes
    for N, K in (
        (1, 8),
        (15, 24),
        (17, 896),
        (33, 64),
        (129, 896),
        (32, 16384),
    ):
        W, X = inputs(N, K)
        check(W, X, config)
        count += 1

    # 2. Alignment tests
    W, X = inputs(513, 897)
    W0, X0 = inputs(17, 64)

    W1 = torch.randn(
        17 * 64 + 1,
        device="cuda", dtype=torch.float16
    )[1:].view(17, 64)

    X1 = torch.randn(
        65, device="cuda", dtype=torch.float16
    )[1:]

    for A, x in ((W, X), (W1, X0), (W0, X1)):
        if V == 1:
            check(A, x, config)
        else:
            expect_error(
                lambda: gemv_tune(A, x, *config),
                "VEC alignment"
            )

        count += 1

    # 3. Empty tensors
    W, X = inputs(0, 8)
    check(W, X, config)
    count += 1

    W, X = inputs(3, 0)
    check(W, X, config)
    count += 1

    print(f"[PASS] BLOCK={B:3d}, VEC={V}, ROWS={R}")

# 4. Invalid configurations
W, X = inputs(32, 896)

for config, message in (
    ((32, 1, 0), "Invalid blockSize"),
    ((1024, 1, 0), "Invalid blockSize"),
    ((256, 3, 1), "Invalid VEC"),
    ((256, 1, 3), "Invalid rowsPerWarp"),
    ((256, 8, 0), "Block per Row requires VEC=1"),
):
    expect_error(
        lambda: gemv_tune(W, X, *config),
        message
    )
    count += 1

torch.cuda.synchronize()

print(f"\nConfigurations: {len(CONFIGS)}/36 passed")
print(f"Total tests: {count}/401 passed")
