import torch

from tests.test_rope import VERSIONS, make_inputs, reference


def shift_tensor(x, shift):
    storage = torch.empty(
        x.numel() + shift,
        dtype=x.dtype,
        device=x.device
    )

    result = storage[shift:].view_as(x)
    result.copy_(x)

    assert result.is_contiguous()

    return result


def main():
    torch.manual_seed(42)

    passed = 0
    total = 0

    cases = [
        ("aligned", []),
        ("unaligned_Q", [0]),
        ("unaligned_K", [1]),
        ("unaligned_Cos", [2]),
        ("unaligned_Sin", [3]),
        ("unaligned_all", [0, 1, 2, 3]),
        ("aligned_with_offset", []),
    ]

    for version in ["v3", "v3_b32"]:
        fn = VERSIONS[version]

        for dtype in [torch.float16, torch.float32]:
            for D in [64, 128]:

                inputs = make_inputs(
                    3, 14, 2, D, dtype
                )

                for name, indices in cases:
                    total += 1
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

                    Q, K, Cos, Sin = tensors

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
                        f"[PASS] {version} | "
                        f"{dtype} | D={D} | {name}"
                    )

    print("\n========== Alignment Test Summary ==========")
    print(f"Passed: {passed}/{total}")
    print("All alignment tests passed.")


if __name__ == "__main__":
    main()
