import argparse
import math
import torch

from minillm.extension import prefill_attention_final


# PyTorch FP32 参考实现
def reference_attention(Q, K, V, causal):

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

    O = torch.matmul(P, V)

    return O


# 随机正确性测试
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

    O = prefill_attention_final(
        Q, K, V, causal
    )

    ref_fp32 = reference_attention(
        Q, K, V, causal
    )

    assert O.shape == Q.shape
    assert O.dtype == torch.float16
    assert O.device == Q.device
    assert O.is_contiguous()
    assert torch.isfinite(O).all().item()

    torch.testing.assert_close(
        O.float(),
        ref_fp32,
        atol=2e-3,
        rtol=2e-3
    )

    diff = (
        O.float() - ref_fp32
    ).abs()

    print(
        f"B={B:<2} "
        f"HQ={H_Q:<2} "
        f"HKV={H_KV:<2} "
        f"S={S:<5} "
        f"D={D:<3} "
        f"Causal={str(causal):<5} "
        f"FP32Error={diff.max().item():.6e} "
        f"PASS"
    )


# GQA 与 Batch 映射测试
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

    O = prefill_attention_final(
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


# 因果掩码测试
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

    O = prefill_attention_final(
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


# 跨 Tile 历史状态修正测试
def check_online_softmax(causal):

    S = 193
    D = 64

    Q = torch.zeros(
        1, 14, S, D,
        device="cuda",
        dtype=torch.float16
    )

    K = torch.zeros(
        1, 2, S, D,
        device="cuda",
        dtype=torch.float16
    )

    V = torch.empty_like(K)

    # 使缩放后的 Score 等于 K 的第0列
    Q[..., 0] = 8.0

    # 四个 Tile 的 Score 分别为 0、4、-2、6
    # 验证历史最大值增大及保持不变的情况
    K[:, :, :64, 0] = 0.0
    K[:, :, 64:128, 0] = 4.0
    K[:, :, 128:192, 0] = -2.0
    K[:, :, 192:, 0] = 6.0

    # 各 Tile 使用不同的 V 数值
    V[:, :, :64].fill_(1.0)
    V[:, :, 64:128].fill_(3.0)
    V[:, :, 128:192].fill_(-2.0)
    V[:, :, 192:].fill_(7.0)

    O = prefill_attention_final(
        Q, K, V, causal
    )

    ref = reference_attention(
        Q, K, V, causal
    )

    assert torch.isfinite(O).all().item()

    torch.testing.assert_close(
        O.float(),
        ref,
        atol=2e-3,
        rtol=2e-3
    )

    error = (O.float() - ref).abs().max().item()

    print(
        f"Online Softmax: "
        f"Causal={causal} "
        f"MaxError={error:.6e} PASS"
    )


# 非默认 CUDA Stream
def check_stream():

    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):

        check_random(
            2, 14, 2, 128, 64, True
        )

    stream.synchronize()

    print("Non-default CUDA Stream: PASS")


# 非法输入测试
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
        (
            "Invalid Head Dimension",
            Q[..., :32].contiguous(),
            K[..., :32].contiguous(),
            V[..., :32].contiguous()
        ),
    ]

    for name, q, k, v in cases:

        try:
            prefill_attention_final(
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
    print("Prefill Attention FINAL Correctness")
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
        (1, 14, 2,   64, 64),
        (1, 14, 2,  128, 64),
        (1, 14, 2,  256, 64),
        (1, 14, 2,  511, 64),
        (1, 14, 2,  512, 64),
        (1, 14, 2,  513, 64),
        (1, 14, 2, 1024, 64),
        (1, 14, 2, 2048, 64),

        (2, 14, 2,   37, 64),
        (2, 14, 2,  128, 64),

        (1, 4,  2,    2, 64),
        (1, 4,  2,    3, 64),
        (1, 4,  2,    4, 64),
        (1, 4,  2,    5, 64),
        (1, 4,  2,   31, 64),
        (1, 4,  2,   32, 64),
        (1, 4,  2,   33, 64),
        (1, 4,  2,   63, 64),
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

    for causal in [True, False]:
        check_online_softmax(causal)
        count += 1

    count += check_invalid_inputs()

    torch.cuda.synchronize()

    print("=" * 90)
    print(f"Total: {count}/{count} PASS")
    print("Prefill Attention FINAL: All tests passed.")
    print("=" * 90)


if __name__ == "__main__":
    main()