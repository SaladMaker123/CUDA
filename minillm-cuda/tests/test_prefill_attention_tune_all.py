import argparse
import runpy
import sys

import torch
import minillm.extension as extension


CONFIGS = {
    0: ("A", 64, 32, 4, 2),
    1: ("B", 16, 32, 1, 2),
    2: ("C", 32, 32, 2, 2),
    3: ("D", 32, 16, 2, 2),
    4: ("E", 64, 16, 4, 2),
    5: ("F", 64, 64, 4, 2),
    6: ("G", 128, 32, 8, 2),
    7: ("H", 64, 32, 4, 1),
}


def make_inputs(s):

    q = torch.randn(
        1, 14, s, 64,
        device="cuda",
        dtype=torch.float16
    )

    k = torch.randn(
        1, 2, s, 64,
        device="cuda",
        dtype=torch.float16
    )

    v = torch.randn_like(k)

    return q, k, v


def reference_attention(q, k, v, causal):

    q = q.float()

    k = k.float().repeat_interleave(7, dim=1)
    v = v.float().repeat_interleave(7, dim=1)

    scores = torch.matmul(
        q, k.transpose(-1, -2)
    ) * 0.125

    if causal:

        s = q.size(2)

        mask = torch.ones(
            s, s,
            device=q.device,
            dtype=torch.bool
        ).triu(1)

        scores = scores.masked_fill(
            mask, float("-inf")
        )

    probabilities = torch.softmax(
        scores, dim=-1
    )

    return torch.matmul(
        probabilities, v
    ).half()


def run_inherited(module_name, config_id):

    original = extension.prefill_attention_tune

    calls = 0

    def selected_operator(q, k, v, causal=True):

        nonlocal calls
        calls += 1

        return original(
            q, k, v,
            causal=causal,
            config_id=config_id
        )

    extension.prefill_attention_tune = selected_operator

    old_argv = sys.argv[:]
    sys.argv = [module_name]

    try:

        try:
            runpy.run_module(
                module_name,
                run_name="__main__"
            )

        except SystemExit as exc:

            if exc.code not in (None, 0):
                raise

    finally:

        extension.prefill_attention_tune = original
        sys.argv = old_argv

    assert calls > 0, "Selected configuration was not executed"

    print(
        f"[PASS] config={config_id}, "
        f"operator calls={calls}"
    )


def run_reference_cases(config_id, lengths):

    torch.manual_seed(42)

    passed = 0

    for s in lengths:

        q, k, v = make_inputs(s)

        for causal in (True, False):

            output = extension.prefill_attention_tune(
                q, k, v,
                causal=causal,
                config_id=config_id
            )

            reference = reference_attention(
                q, k, v, causal
            )

            torch.cuda.synchronize()

            assert torch.isfinite(output).all().item()

            torch.testing.assert_close(
                output,
                reference,
                atol=2e-3,
                rtol=2e-3
            )

            max_error = (
                output.float() - reference.float()
            ).abs().max().item()

            passed += 1

            print(
                f"[PASS] config={config_id} "
                f"S={s} causal={causal} "
                f"max_error={max_error:.8f}"
            )

    print(f"[PASS] reference cases: {passed}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=int,
        choices=range(8),
        required=True
    )

    parser.add_argument(
        "--suite",
        choices=[
            "normal",
            "special",
            "boundary",
            "quick",
            "full"
        ],
        required=True
    )

    args = parser.parse_args()

    config_id = args.config

    name, q_tile, kv_tile, warps, buffers = CONFIGS[config_id]

    print(
        f"CONFIG {name}: "
        f"Q_TILE={q_tile}, "
        f"KV_TILE={kv_tile}, "
        f"WARPS={warps}, "
        f"BUFFERS={buffers}"
    )

    if args.suite in ("normal", "full"):

        run_inherited(
            "tests.test_prefill_attention_tune",
            config_id
        )

    if args.suite in ("special", "full"):

        run_inherited(
            "tests.test_prefill_attention_tune_special",
            config_id
        )

    if args.suite in ("boundary", "special", "full"):

        run_reference_cases(
            config_id,
            (191, 192, 193, 255, 256, 257)
        )

    if args.suite == "quick":

        run_reference_cases(
            config_id,
            (1, 17, 37, 65, 129)
        )

    print(
        f"[PASS] CONFIG {name} "
        f"SUITE {args.suite}"
    )


if __name__ == "__main__":
    main()
