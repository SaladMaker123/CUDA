import torch

from minillm.extension import (
    get_extension,
    rope_final,
)

from tests.test_rope import make_inputs
from tests.test_rope_alignment import shift_tensor
from tests.test_rope_head_reuse import check


def test_dispatch():
    passed = 0

    cases = {
        64: [
            0, 1, 37,
            127, 128, 129, 130,
            191, 192, 193, 194,
            4096, 4097,
        ],

        128: [
            0, 1,
            159, 160, 161, 162,
            223, 224, 225, 226,
            511, 512, 513, 514,
            1535, 1536, 1537, 1538,
            4096, 4097,
        ],
    }

    for D, token_counts in cases.items():
        for T in token_counts:

            Q, K, Cos, Sin = make_inputs(
                T, 14, 2, D, torch.float16
            )

            theta = torch.randn_like(
                Cos, dtype=torch.float32
            )

            Cos = theta.cos().to(torch.float16)
            Sin = theta.sin().to(torch.float16)

            check(
                rope_final,
                (Q, K, Cos, Sin)
            )

            passed += 1

            print(
                f"[PASS] Dispatch | "
                f"T={T:4d} | D={D}"
            )

    return passed


def test_fp32():
    passed = 0

    for D in [64, 128]:
        for T in [1, 129, 257, 4096]:

            inputs = make_inputs(
                T, 14, 2, D, torch.float32
            )

            check(rope_final, inputs)

            passed += 1

            print(
                f"[PASS] FP32 | "
                f"T={T:4d} | D={D}"
            )

    return passed


def test_alignment():
    passed = 0

    shapes = [
        (3, 64),
        (129, 64),
        (225, 128),
    ]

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
        for T, D in shapes:

            inputs = make_inputs(
                T, 14, 2, D, dtype
            )

            for name, indices in cases:

                tensors = list(inputs)

                if name == "aligned_with_offset":

                    shift = (
                        16 // tensors[0].element_size()
                    )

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

                check(rope_final, tensors)

                passed += 1

                print(
                    f"[PASS] Alignment | "
                    f"{dtype} | T={T} | "
                    f"D={D} | {name}"
                )

    return passed


@torch.inference_mode()
def main():
    torch.manual_seed(42)

    get_extension()

    print("\n========== Dispatch Test ==========")
    dispatch = test_dispatch()

    print("\n========== FP32 Fallback ==========")
    fp32 = test_fp32()

    print("\n========== Alignment Test ==========")
    alignment = test_alignment()

    print("\n========== Final Test Summary ==========")
    print(f"Dispatch:  {dispatch}/33")
    print(f"FP32:      {fp32}/8")
    print(f"Alignment: {alignment}/42")
    print(f"Total:     {dispatch + fp32 + alignment}/83")

    assert dispatch == 33
    assert fp32 == 8
    assert alignment == 42

    print("All Final tests passed.")


if __name__ == "__main__":
    main()
