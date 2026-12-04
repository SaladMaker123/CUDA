import torch

from tests.test_rope import (
    VERSIONS,
    make_inputs,
    reference,
)

from tests.test_rope_alignment import shift_tensor


def check(fn, inputs):
    Qref, Kref = reference(*inputs)
    Qout, Kout = fn(*inputs)

    torch.cuda.synchronize()

    torch.testing.assert_close(
        Qout, Qref, atol=0, rtol=0
    )

    torch.testing.assert_close(
        Kout, Kref, atol=0, rtol=0
    )


def test_head_mapping(fn):
    passed = 0

    token_sizes = [
        0, 1,
        3, 4, 5,
        7, 8, 9,
        15, 16, 17,
        31, 32, 33,
        37,
    ]

    for D in [64, 128]:
        for T in token_sizes:

            Q, K, Cos, Sin = make_inputs(
                T, 14, 2, D, torch.float16
            )

            # Use non-trivial rotation coefficients
            theta = torch.randn_like(
                Cos, dtype=torch.float32
            )

            Cos = theta.cos().to(torch.float16)
            Sin = theta.sin().to(torch.float16)

            check(fn, (Q, K, Cos, Sin))

            threads_per_token = D // 2
            total_threads = T * threads_per_token

            blocks = (total_threads + 255) // 256

            passed += 1

            print(
                f"[PASS] T={T:3d} | "
                f"D={D:3d} | "
                f"Threads={total_threads:5d} | "
                f"Blocks={blocks}"
            )

    return passed


def test_alignment(fn):
    passed = 0

    cases = [
        ("aligned", []),
        ("unaligned_Q", [0]),
        ("unaligned_K", [1]),
        ("unaligned_Cos", [2]),
        ("unaligned_Sin", [3]),
        ("unaligned_all", [0, 1, 2, 3]),
        ("aligned_with_offset", []),
    ]

    for dtype in [torch.float16, torch.float32]:
        for D in [64, 128]:

            inputs = make_inputs(
                3, 14, 2, D, dtype
            )

            for name, indices in cases:

                tensors = list(inputs)

                if name == "aligned_with_offset":
                    shift = 16 // tensors[0].element_size()

                    tensors = [
                        shift_tensor(x, shift)
                        for x in tensors
                    ]

                else:
                    for i in indices:
                        tensors[i] = shift_tensor(
                            tensors[i], 1
                        )

                for i, x in enumerate(tensors):
                    assert x.is_contiguous()

                    if i in indices:
                        assert x.data_ptr() % 16 != 0
                    else:
                        assert x.data_ptr() % 16 == 0

                check(fn, tensors)

                passed += 1

                print(
                    f"[PASS] {dtype} | "
                    f"D={D} | {name}"
                )

    return passed


@torch.inference_mode()
def main():
    torch.manual_seed(42)

    fn = VERSIONS["v5"]

    print("\n========== Head Mapping ==========")
    mapping = test_head_mapping(fn)

    print("\n========== Alignment ==========")
    alignment = test_alignment(fn)

    print("\n========== Test Summary ==========")
    print(f"Head Mapping: {mapping}/30")
    print(f"Alignment:    {alignment}/28")
    print(f"Total:        {mapping + alignment}/58")


if __name__ == "__main__":
    main()
