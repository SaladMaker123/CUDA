import math
import itertools
import torch

from minillm.extension import prefill_attention_final


# 创建指定地址偏移的连续张量
def make_tensor(shape, offset):
    numel = math.prod(shape)

    storage = torch.randn(
        numel + offset,
        device="cuda",
        dtype=torch.float16
    )

    tensor = storage[offset:].view(shape)

    assert tensor.is_contiguous()
    assert (tensor.data_ptr() % 16 == 0) == (offset == 0)

    return tensor


# FP32 参考计算
def reference(Q, K, V, causal):
    group_size = Q.size(1) // K.size(1)

    K = K.float().repeat_interleave(
        group_size, dim=1
    )

    V = V.float().repeat_interleave(
        group_size, dim=1
    )

    scores = torch.matmul(
        Q.float(),
        K.transpose(-1, -2)
    ) / math.sqrt(Q.size(-1))

    if causal:
        S = Q.size(2)

        mask = torch.ones(
            S, S,
            device=Q.device,
            dtype=torch.bool
        ).triu(1)

        scores = scores.masked_fill(
            mask,
            float("-inf")
        )

    weights = torch.softmax(scores, dim=-1)

    return torch.matmul(weights, V).half()


# 执行单项正确性测试
def check(Q, K, V, causal, name):
    actual = prefill_attention_final(
        Q, K, V, causal
    )

    expected = reference(
        Q, K, V, causal
    )

    torch.cuda.synchronize()

    assert torch.isfinite(actual).all().item()

    error = (
        actual.float() - expected.float()
    ).abs()

    max_error = error.max().item()
    mean_error = error.mean().item()

    torch.testing.assert_close(
        actual,
        expected,
        atol=2e-3,
        rtol=2e-3
    )

    print(
        f"[PASS] {name} "
        f"max_error={max_error:.8f} "
        f"mean_error={mean_error:.8f}"
    )


def main():
    torch.manual_seed(2026)

    torch.backends.cuda.matmul.allow_tf32 = False

    total = 0

    # 第一组：Q Tile 与 KV Tile 边界测试
    for S in [
        1, 15, 16, 17,
        31, 32, 33,
        63, 64, 65,
        127, 128, 129
    ]:
        Q = make_tensor((1, 14, S, 64), 0)
        K = make_tensor((1, 2, S, 64), 0)
        V = make_tensor((1, 2, S, 64), 0)

        for causal in [True, False]:
            check(
                Q, K, V, causal,
                f"Boundary S={S} causal={causal}"
            )

            total += 1

    # 第二组：Q、K、V 地址对齐组合
    for S in [17, 65, 129]:

        for offsets in itertools.product(
            [0, 1], repeat=3
        ):
            q_offset, k_offset, v_offset = offsets

            Q = make_tensor(
                (1, 14, S, 64), q_offset
            )

            K = make_tensor(
                (1, 2, S, 64), k_offset
            )

            V = make_tensor(
                (1, 2, S, 64), v_offset
            )

            for causal in [True, False]:
                check(
                    Q, K, V, causal,
                    f"Alignment S={S} "
                    f"offsets={offsets} "
                    f"causal={causal}"
                )

                total += 1

    # 第三组：多 KV Tile 与数值稳定性测试
    for S in [256, 512, 1024]:

        for factor in [1.0, 4.0, 8.0]:

            Q = make_tensor(
                (1, 14, S, 64), 0
            ) * factor

            K = make_tensor(
                (1, 2, S, 64), 0
            ) * factor

            V = make_tensor(
                (1, 2, S, 64), 0
            )

            for causal in [True, False]:
                check(
                    Q, K, V, causal,
                    f"Numerical S={S} "
                    f"factor={factor} "
                    f"causal={causal}"
                )

                total += 1

    print(f"\nFINAL Special Tests: {total}/{total} PASS")


if __name__ == "__main__":
    main()
