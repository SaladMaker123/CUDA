import argparse
import math
import torch

from minillm.extension import prefill_attention_v0


# PyTorch Reference
def reference_attention(Q, K, V, causal, fp16_intermediate=False):

    group_size = Q.size(1) // K.size(1)

    K = K.repeat_interleave(group_size, dim=1)
    V = V.repeat_interleave(group_size, dim=1)

    Q = Q.float()
    K = K.float()
    V = V.float()

    scale = 1.0 / math.sqrt(Q.size(-1))

    A = torch.matmul(
        Q,
        K.transpose(-2, -1)
    ) * scale

    if fp16_intermediate:
        A = A.half()

    if causal:
        S = Q.size(-2)

        mask = torch.ones(
            (S, S),
            dtype=torch.bool,
            device=Q.device
        ).triu(1)

        A = A.masked_fill(
            mask,
            float("-inf")
        )

    P = torch.softmax(
        A.float(),
        dim=-1
    )

    if fp16_intermediate:
        P = P.half().float()

    O = torch.matmul(P, V)

    return O.half()


# Random Correctness Test
def check_random(B, H_Q, H_KV, S, D, causal):

    Q = torch.randn(
        B, H_Q, S, D,
        device="cuda",
        dtype=torch.float16
    )

    K = torch.randn(
        B, H_KV, S, D,
        device="cuda",
        dtype=torch.float16
    )

    V = torch.randn_like(K)

    O = prefill_attention_v0(
        Q, K, V, causal
    )

    ref_fp32 = reference_attention(
        Q, K, V, causal
    )

    ref_fp16 = reference_attention(
        Q, K, V, causal,
        fp16_intermediate=True
    )

    assert O.shape == Q.shape
    assert O.dtype == torch.float16
    assert O.device == Q.device
    assert O.is_contiguous()
    assert torch.isfinite(O).all().item()

    torch.testing.assert_close(
        O,
        ref_fp16,
        atol=2e-3,
        rtol=2e-3
    )

    torch.testing.assert_close(
        O,
        ref_fp32,
        atol=4e-3,
        rtol=4e-3
    )

    diff_fp32 = (
        O.float() - ref_fp32.float()
    ).abs()

    diff_fp16 = (
        O.float() - ref_fp16.float()
    ).abs()

    print(
        f"B={B:<2} "
        f"HQ={H_Q:<2} "
        f"HKV={H_KV:<2} "
        f"S={S:<5} "
        f"D={D:<3} "
        f"Causal={str(causal):<5} "
        f"FP32Error={diff_fp32.max().item():.6e} "
        f"FP16Error={diff_fp16.max().item():.6e} "
        f"PASS"
    )


# GQA and Batch Mapping
def check_gqa_mapping():

    Q = torch.zeros(
        2, 14, 8, 64,
        device="cuda",
        dtype=torch.float16
    )

    K = torch.zeros(
        2, 2, 8, 64,
        device="cuda",
        dtype=torch.float16
    )

    V = torch.empty_like(K)

    V[0, 0].fill_(1.0)
    V[0, 1].fill_(2.0)
    V[1, 0].fill_(3.0)
    V[1, 1].fill_(4.0)

    O = prefill_attention_v0(
        Q, K, V, False
    )

    expected = torch.empty_like(Q)

    expected[0, :7].fill_(1.0)
    expected[0, 7:].fill_(2.0)
    expected[1, :7].fill_(3.0)
    expected[1, 7:].fill_(4.0)

    torch.testing.assert_close(
        O,
        expected,
        atol=0,
        rtol=0
    )

    print("GQA and Batch Mapping: PASS")


# Causal Mask
def check_causal_mask():

    Q = torch.zeros(
        1, 14, 4, 64,
        device="cuda",
        dtype=torch.float16
    )

    K = torch.zeros(
        1, 2, 4, 64,
        device="cuda",
        dtype=torch.float16
    )

    V = torch.empty_like(K)

    V[:, :, 0].fill_(1.0)
    V[:, :, 1].fill_(3.0)
    V[:, :, 2].fill_(5.0)
    V[:, :, 3].fill_(7.0)

    O = prefill_attention_v0(
        Q, K, V, True
    )

    expected = torch.tensor(
        [1.0, 2.0, 3.0, 4.0],
        device="cuda",
        dtype=torch.float16
    ).view(
        1, 1, 4, 1
    ).expand_as(O)

    torch.testing.assert_close(
        O,
        expected,
        atol=1e-3,
        rtol=0
    )

    print("Causal Mask: PASS")


# Non-default CUDA Stream
def check_stream():

    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):

        check_random(
            2, 14, 2, 128, 64, True
        )

    stream.synchronize()

    print("Non-default CUDA Stream: PASS")


# Invalid Input
def check_invalid_inputs():

    Q = torch.randn(
        1, 14, 32, 64,
        device="cuda",
        dtype=torch.float16
    )

    K = torch.randn(
        1, 2, 32, 64,
        device="cuda",
        dtype=torch.float16
    )

    V = torch.randn_like(K)

    cases = [
        (
            "CPU Tensor",
            Q.cpu(), K, V
        ),
        (
            "Invalid Dtype",
            Q.float(), K, V
        ),
        (
            "Non-contiguous Input",
            Q.transpose(-1, -2), K, V
        ),
        (
            "Invalid GQA Ratio",
            Q[:, :3].contiguous(), K, V
        ),
        (
            "Invalid V Shape",
            Q, K, V[:, :, :16].contiguous()
        ),
        (
            "Empty Sequence",
            Q[:, :, :0].contiguous(),
            K[:, :, :0].contiguous(),
            V[:, :, :0].contiguous()
        ),
    ]

    for name, q, k, v in cases:

        try:
            prefill_attention_v0(
                q, k, v, True
            )

        except RuntimeError:
            print(f"{name}: PASS")

        else:
            raise AssertionError(
                f"{name}: expected RuntimeError"
            )

    return len(cases)


@torch.no_grad()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    print("=" * 90)
    print("Prefill Attention V0 Correctness")
    print(torch.cuda.get_device_name(0))
    print("=" * 90)

    cases = [
        # B, H_Q, H_KV, S, D

        (1, 1,  1,    1, 64),
        (1, 1,  1,    4, 64),
        (1, 4,  4,   37, 64),
        (1, 4,  2,   65, 64),

        (1, 14, 2,   16, 64),
        (1, 14, 2,   37, 64),
        (1, 14, 2,  128, 64),
        (1, 14, 2,  256, 64),
        (1, 14, 2,  511, 64),
        (1, 14, 2,  512, 64),
        (1, 14, 2,  513, 64),
        (1, 14, 2, 1024, 64),
        (1, 14, 2, 2048, 64),

        (2, 14, 2,   37, 64),
        (2, 14, 2,  128, 64),

        (1, 4,  2,   33, 63),
        (1, 2,  1, 4097, 64),
    ]

    if args.quick:
        cases = [
            (1, 1,  1,   1, 64),
            (1, 14, 2,  37, 64),
            (2, 14, 2, 129, 64),
        ]

    count = 0

    for case in cases:

        for causal in [True, False]:

            check_random(
                *case,
                causal
            )

            count += 1

    check_gqa_mapping()
    count += 1

    check_causal_mask()
    count += 1

    check_stream()
    count += 1

    count += check_invalid_inputs()

    torch.cuda.synchronize()

    print("=" * 90)
    print(f"Total: {count}/{count} PASS")
    print("Prefill Attention V0: All tests passed.")
    print("=" * 90)


if __name__ == "__main__":
    main()