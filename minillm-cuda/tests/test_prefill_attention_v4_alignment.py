import math
import torch

from minillm.extension import prefill_attention_v4


# 创建指定地址偏移的连续张量
def make_tensor(shape, offset):
    numel = math.prod(shape)

    storage = torch.randn(
        numel + offset,
        device="cuda",
        dtype=torch.float16
    )

    return storage[offset:].view(shape)


# FP32 参考计算
def reference(Q, K, V, causal):
    group_size = Q.size(1) // K.size(1)

    K = K.float().repeat_interleave(group_size, dim=1)
    V = V.float().repeat_interleave(group_size, dim=1)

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

        scores = scores.masked_fill(mask, float("-inf"))

    weights = torch.softmax(scores, dim=-1)

    return torch.matmul(weights, V).half()


def main():
    torch.manual_seed(2026)

    torch.backends.cuda.matmul.allow_tf32 = False

    total = 0
    passed = 0

    # 覆盖 Q Tile 和 KV Tile 的边界
    for S in [3, 32, 33, 63, 64, 65, 129]:

        Q = make_tensor((1, 14, S, 64), 0)

        for k_offset, v_offset in [
            (0, 0),
            (1, 0),
            (0, 1),
            (1, 1)
        ]:
            K = make_tensor((1, 2, S, 64), k_offset)
            V = make_tensor((1, 2, S, 64), v_offset)

            assert K.is_contiguous()
            assert V.is_contiguous()

            k_aligned = K.data_ptr() % 16 == 0
            v_aligned = V.data_ptr() % 16 == 0

            assert k_aligned == (k_offset == 0)
            assert v_aligned == (v_offset == 0)

            mode = (
                "Vectorized"
                if k_aligned and v_aligned
                else "Scalar"
            )

            for causal in [True, False]:

                total += 1

                actual = prefill_attention_v4(
                    Q, K, V, causal
                )

                expected = reference(
                    Q, K, V, causal
                )

                torch.cuda.synchronize()

                max_error = (
                    actual.float() - expected.float()
                ).abs().max().item()

                assert torch.isfinite(actual).all().item()

                torch.testing.assert_close(
                    actual,
                    expected,
                    atol=2e-3,
                    rtol=2e-3
                )

                passed += 1

                print(
                    f"[PASS] S={S:3d} "
                    f"K_offset={k_offset} "
                    f"V_offset={v_offset} "
                    f"causal={str(causal):5s} "
                    f"path={mode:10s} "
                    f"max_error={max_error:.8f}"
                )

    print(f"\nAlignment tests: {passed}/{total} PASS")


if __name__ == "__main__":
    main()
