import argparse
import runpy
import sys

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


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=int,
        choices=range(8),
        required=True
    )

    args = parser.parse_args()

    config_id = args.config

    name, q_tile, kv_tile, warps, buffers = CONFIGS[config_id]

    # 使用独立的临时版本名称
    # 避免覆盖历史 V9 测试结果

    version = f"v9{config_id}"

    calls = 0

    def selected_operator(q, k, v, causal=True):

        nonlocal calls
        calls += 1

        return extension.prefill_attention_tune(
            q, k, v,
            causal=causal,
            config_id=config_id
        )

    setattr(
        extension,
        f"prefill_attention_{version}",
        selected_operator
    )

    print("=" * 60)
    print(f"CONFIG: {name}")
    print(f"CONFIG_ID: {config_id}")
    print(f"BENCHMARK_ALIAS: {version}")
    print(f"Q_TILE: {q_tile}")
    print(f"KV_TILE: {kv_tile}")
    print(f"WARPS: {warps}")
    print(f"BUFFERS: {buffers}")
    print("=" * 60)

    # 直接复用现有 Full Benchmark

    sys.argv = [
        "benchmark_prefill_attention",
        "--versions",
        version
    ]

    try:
        runpy.run_module(
            "benchmarks.benchmark_prefill_attention",
            run_name="__main__"
        )

    except SystemExit as exc:

        if exc.code not in (None, 0):
            raise

    assert calls > 0, "Selected configuration was not executed"

    print(f"[PASS] CONFIG {name}, calls={calls}")


if __name__ == "__main__":
    main()
