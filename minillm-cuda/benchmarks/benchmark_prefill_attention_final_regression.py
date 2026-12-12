import csv
import statistics
from pathlib import Path

import torch

from minillm.extension import (
    prefill_attention_final,
    prefill_attention_tune,
)

from benchmarks.benchmark_prefill_attention_final_verify import (
    capture_graph,
    measure_graph,
    graph_ops,
)

from tests.test_prefill_attention_final_dispatch import (
    check_case,
)


RESULT_DIR = Path(
    "/workspace/MiniLLM-CUDA/operators/"
    "prefill_attention/results/final_regression"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# S, 原配置, 新配置
CASES = [
    (16, 4, 4),
    (17, 3, 0),
    (18, 3, 0),
    (19, 3, 0),
    (24, 3, 0),
    (30, 3, 0),
    (31, 3, 0),
    (32, 3, 4),
    (33, 3, 3),
    (37, 3, 3),
    (64, 3, 3),
    (384, 2, 2),
    (385, 2, 0),
    (386, 2, 0),
    (400, 2, 0),
    (447, 2, 0),
    (448, 2, 0),
    (480, 2, 0),
    (510, 2, 0),
    (511, 2, 0),
    (512, 2, 2),
    (513, 0, 0),
    (4096, 0, 0),
]

NAMES = {
    0: "A",
    2: "C",
    3: "D",
    4: "E",
}


def write_csv(filename, rows):

    path = RESULT_DIR / filename

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"[PASS] {filename}: {len(rows)} rows")


@torch.inference_mode()
def main():

    torch.manual_seed(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    raw_rows = []
    summary_rows = []

    for s, old_id, new_id in CASES:

        print(f"\n========== S={s} ==========")

        # 额外验证修正后分发及 FP32 参考结果
        check_case(
            1, 14, 2,
            s, True,
            new_id
        )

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

        operators = {
            "final": lambda:
                prefill_attention_final(
                    q, k, v, True
                ),

            "old_config": lambda:
                prefill_attention_tune(
                    q, k, v, True, old_id
                ),

            "new_config": lambda:
                prefill_attention_tune(
                    q, k, v, True, new_id
                ),

            "baseline_A": lambda:
                prefill_attention_tune(
                    q, k, v, True, 0
                ),
        }

        # 验证 Final 与新配置输出完全一致
        torch.testing.assert_close(
            operators["final"](),
            operators["new_config"](),
            atol=0,
            rtol=0
        )

        ops = graph_ops(s)

        graphs = {
            name: capture_graph(fn, ops)
            for name, fn in operators.items()
        }

        names = list(operators)

        measurements = {
            name: [] for name in names
        }

        # 三轮测试，轮换执行顺序
        for round_id in range(3):

            shift = round_id % len(names)

            order = names[shift:] + names[:shift]

            for name in order:

                graph, outputs = graphs[name]

                elapsed = measure_graph(
                    graph,
                    ops
                )

                measurements[name].append(elapsed)

                raw_rows.append({
                    "S": s,
                    "old_config": NAMES[old_id],
                    "new_config": NAMES[new_id],
                    "implementation": name,
                    "round": round_id + 1,
                    "graph_ops": ops,
                    "us": elapsed,
                    "status": "PASS",
                })

        final_us = statistics.median(
            measurements["final"]
        )

        old_us = statistics.median(
            measurements["old_config"]
        )

        new_us = statistics.median(
            measurements["new_config"]
        )

        baseline_us = statistics.median(
            measurements["baseline_A"]
        )

        reduction = (
            1.0 - final_us / old_us
        ) * 100.0

        summary_rows.append({
            "S": s,
            "old_config": NAMES[old_id],
            "new_config": NAMES[new_id],
            "old_config_us": old_us,
            "new_config_us": new_us,
            "final_us": final_us,
            "baseline_A_us": baseline_us,
            "final_min_round_us": min(
                measurements["final"]
            ),
            "final_max_round_us": max(
                measurements["final"]
            ),
            "reduction_percent": reduction,
            "status": "PASS",
        })

        print(
            f"S={s:4d} | "
            f"{NAMES[old_id]} -> {NAMES[new_id]} | "
            f"OLD={old_us:.3f} us | "
            f"FINAL={final_us:.3f} us | "
            f"REDUCTION={reduction:.2f}%"
        )

        del graphs
        del graph, outputs

        torch.cuda.synchronize()

    write_csv(
        "prefill_attention_final_regression_raw.csv",
        raw_rows
    )

    write_csv(
        "prefill_attention_final_regression_summary.csv",
        summary_rows
    )

    print("ALL REGRESSION BENCHMARKS PASSED")


if __name__ == "__main__":
    main()
