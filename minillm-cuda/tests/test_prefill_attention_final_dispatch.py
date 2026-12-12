import argparse

import torch

from minillm.extension import (
    prefill_attention_final,
    prefill_attention_tune,
)


# Final 参数分发边界
DISPATCH_CASES = [
    (1, 4),
    (15, 4),
    (16, 4),
    (17, 0),
    (18, 0),
    (31, 0),
    (32, 4),
    (33, 3),
    (37, 3),
    (63, 3),
    (64, 3),
    (65, 0),
    (66, 0),
    (127, 0),
    (128, 0),
    (129, 0),
    (255, 0),
    (256, 0),
    (257, 0),
    (382, 0),
    (383, 0),
    (384, 2),
    (385, 0),
    (447, 0),
    (448, 0),
    (511, 0),
    (512, 2),
    (513, 0),
    (514, 0),
    (1024, 0),
]


# B, HQ, HKV, S, Causal
FALLBACK_CASES = [
    (2, 14, 2, 16, True),
    (2, 14, 2, 37, True),
    (2, 14, 2, 512, True),
    (4, 14, 2, 64, True),

    (1, 4, 2, 16, True),
    (1, 4, 2, 37, True),
    (1, 8, 2, 64, True),
    (1, 14, 1, 512, True),
    (1, 14, 7, 37, True),

    (1, 14, 2, 16, False),
    (1, 14, 2, 37, False),
    (1, 14, 2, 64, False),
    (1, 14, 2, 384, False),
    (1, 14, 2, 512, False),
]


CONFIG_NAMES = {
    0: "A",
    2: "C",
    3: "D",
    4: "E",
}


def make_inputs(b, hq, hkv, s):

    q = torch.randn(
        b, hq, s, 64,
        device="cuda",
        dtype=torch.float16
    )

    k = torch.randn(
        b, hkv, s, 64,
        device="cuda",
        dtype=torch.float16
    )

    v = torch.randn_like(k)

    return q, k, v


def reference_attention(q, k, v, causal):

    group_size = q.size(1) // k.size(1)

    q_fp32 = q.float()

    k_fp32 = k.float().repeat_interleave(
        group_size,
        dim=1
    )

    v_fp32 = v.float().repeat_interleave(
        group_size,
        dim=1
    )

    scores = torch.matmul(
        q_fp32,
        k_fp32.transpose(-1, -2)
    ) * 0.125

    if causal:

        s = q.size(2)

        mask = torch.ones(
            s, s,
            device=q.device,
            dtype=torch.bool
        ).triu(1)

        scores = scores.masked_fill(
            mask,
            float("-inf")
        )

    probabilities = torch.softmax(
        scores,
        dim=-1
    )

    return torch.matmul(
        probabilities,
        v_fp32
    ).half()


def check_case(b, hq, hkv, s, causal, expected_config):

    q, k, v = make_inputs(
        b, hq, hkv, s
    )

    final_output = prefill_attention_final(
        q, k, v,
        causal=causal
    )

    tune_output = prefill_attention_tune(
        q, k, v,
        causal=causal,
        config_id=expected_config
    )

    reference = reference_attention(
        q, k, v,
        causal
    )

    torch.cuda.synchronize()

    assert final_output.shape == q.shape

    assert final_output.dtype == q.dtype

    assert final_output.device == q.device

    assert torch.isfinite(final_output).all().item()

    # Final 输出应与预期 Tune 配置完全一致
    torch.testing.assert_close(
        final_output,
        tune_output,
        atol=0,
        rtol=0
    )

    # 同时与 FP32 Attention 参考结果对比
    torch.testing.assert_close(
        final_output,
        reference,
        atol=2e-3,
        rtol=2e-3
    )

    max_error = (
        final_output.float() - reference.float()
    ).abs().max().item()

    print(
        f"[PASS] B={b} HQ={hq} HKV={hkv} "
        f"S={s} Causal={causal} "
        f"ExpectedConfig={CONFIG_NAMES[expected_config]} "
        f"MaxError={max_error:.8f}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    passed = 0

    if args.quick:

        cases = [
            (16, 4),
            (17, 0),
            (65, 0),
            (384, 2),
            (513, 0),
        ]

        for s, config_id in cases:

            check_case(
                1, 14, 2,
                s, True,
                config_id
            )

            passed += 1

        check_case(
            2, 14, 2,
            37, True, 0
        )

        passed += 1

        check_case(
            1, 14, 2,
            37, False, 0
        )

        passed += 1

    else:

        print("========== DISPATCH BOUNDARY ==========")

        for s, config_id in DISPATCH_CASES:

            check_case(
                1, 14, 2,
                s, True,
                config_id
            )

            passed += 1

        print("========== FALLBACK PATH ==========")

        for b, hq, hkv, s, causal in FALLBACK_CASES:

            check_case(
                b, hq, hkv,
                s, causal, 0
            )

            passed += 1

    print(
        f"Final Dispatch Tests: "
        f"{passed}/{passed} PASS"
    )


if __name__ == "__main__":
    main()
