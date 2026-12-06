import torch

from minillm.extension import softmax_final


def check(X):
    Y = softmax_final(X)
    ref = torch.softmax(X, dim=-1)

    torch.testing.assert_close(
        Y, ref,
        atol=1e-5,
        rtol=1e-3,
        equal_nan=True,
    )


def main():

    torch.manual_seed(42)

    rows = [
        1, 3,
        31, 32, 33,
        127, 128, 129,
        8191, 8192, 8193,
    ]

    cols = [
        1, 7, 8, 16, 37,
        63, 64, 65,
        127, 128, 129,
        255, 256, 257,
        511, 512, 513,
        1023, 1024, 1025,
        2048, 4095, 4096, 4097,
        8192, 32768,
    ]

    count = 0

    # Shape dispatch boundaries
    for M in rows:
        for N in cols:

            # Avoid excessive memory consumption
            if M * N > 16 * 1024 * 1024:
                continue

            X = torch.randn(
                M, N,
                device="cuda",
                dtype=torch.float16,
            )

            check(X)

            count += 1

    print(
        f"Shape dispatch tests: "
        f"{count}/{count} passed"
    )

    alignment_count = 0

    # Address alignment fallback
    for M in [3, 129, 8192]:
        for N in [64, 128, 512, 1024, 2048, 4096]:
            for offset in [0, 1, 2, 4]:

                storage = torch.randn(
                    M * N + offset,
                    device="cuda",
                    dtype=torch.float16,
                )

                X = storage[offset:].view(M, N)

                check(X)

                alignment_count += 1

    print(
        f"Alignment tests: "
        f"{alignment_count}/{alignment_count} passed"
    )

    special_count = 0

    # Special floating-point values
    for N in [
        1, 37, 64, 128, 512,
        1024, 2048, 4096, 32768,
    ]:

        X = torch.randn(
            7, N,
            device="cuda",
            dtype=torch.float16,
        )

        X[0].mul_(20)
        X[1].zero_()

        X[2].fill_(-float("inf"))
        X[2, 0] = 0

        X[3].fill_(-float("inf"))
        X[4, 0] = float("inf")
        X[5, 0] = float("nan")

        X[6].fill_(-65504)
        X[6, 0] = 65504

        check(X)

        special_count += 1

    torch.cuda.synchronize()

    print(
        f"Special-value tests: "
        f"{special_count}/{special_count} passed"
    )

    total = (
        count +
        alignment_count +
        special_count
    )

    print(f"\nTotal: {total}/{total} passed")
    print("Final softmax: All tests passed.")


if __name__ == "__main__":
    main()
