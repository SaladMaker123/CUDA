import torch

from tests.test_rope import VERSIONS, make_inputs, reference


def main():
    torch.manual_seed(42)

    fn = VERSIONS["v4"]

    token_sizes = [
        1, 2, 3, 4,
        5, 6, 7, 8,
        15, 16, 17,
        31, 32, 33,
        63, 64, 65
    ]

    passed = 0
    total = 0

    for D in [64, 128]:
        for T in token_sizes:

            total += 1

            Q, K, Cos, Sin = make_inputs(
                T, 14, 2, D, torch.float16
            )

            groups_per_head = D // 2 // 8

            q_groups = T * 14 * groups_per_head
            k_groups = T * 2 * groups_per_head

            k_group_base = (q_groups + 31) // 32 * 32

            padding = k_group_base - q_groups
            total_groups = k_group_base + k_groups

            blocks = (total_groups + 255) // 256

            Qref, Kref = reference(Q, K, Cos, Sin)

            Qout, Kout = fn(Q, K, Cos, Sin)

            torch.cuda.synchronize()

            torch.testing.assert_close(
                Qout, Qref, atol=0, rtol=0
            )

            torch.testing.assert_close(
                Kout, Kref, atol=0, rtol=0
            )

            passed += 1

            print(
                f"[PASS] T={T:3d} | "
                f"D={D:3d} | "
                f"Q={q_groups:5d} | "
                f"K={k_groups:4d} | "
                f"Padding={padding:2d} | "
                f"Blocks={blocks}"
            )

    print("\n========== Padding Test Summary ==========")
    print(f"Passed: {passed}/{total}")
    print("All padding tests passed.")


if __name__ == "__main__":
    main()
