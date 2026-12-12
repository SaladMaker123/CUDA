import csv
import runpy
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import flashinfer
import minillm.extension as extension


ROOT = Path(
    "/workspace/MiniLLM-CUDA/operators/prefill_attention/results"
)

RESULT_DIR = ROOT / "final"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

STANDARD_LENGTHS = [
    16, 37, 64, 128, 256,
    512, 1024, 2048, 4096
]

BOUNDARY_LENGTHS = [
    1, 15, 16, 17, 18,
    31, 32, 33, 37,
    63, 64, 65, 66,
    128, 256, 320,
    382, 383, 384, 385,
    447, 448,
    511, 512, 513, 514, 576
]

CONFIGS = {
    "A": 0,
    "C": 2,
    "D": 3,
    "E": 4,
}


# ============================================================
# 1. 复用原有 Full Benchmark 和 Profile
# ============================================================

def run_existing(mode):

    # 使用临时别名兼容已有版本解析逻辑
    setattr(
        extension,
        "prefill_attention_v98",
        extension.prefill_attention_final
    )

    if mode == "full":

        sys.argv = [
            "benchmark_prefill_attention",
            "--versions", "v98"
        ]

        module = "benchmarks.benchmark_prefill_attention"

    else:

        s = sys.argv[2]

        sys.argv = [
            "profile_prefill_attention",
            "--version", "v98",
            "--seq-len", s
        ]

        module = "benchmarks.profile_prefill_attention"

    runpy.run_module(
        module,
        run_name="__main__"
    )


# ============================================================
# 2. Final 预期分发配置
# ============================================================

def expected_config(s):

    if s <= 16 or s == 32:
        return "E"

    if 33 <= s <= 64:
        return "D"

    if s == 384 or s == 512:
        return "C"

    return "A"


# ============================================================
# 3. CUDA Graph 计时
# ============================================================

def graph_ops(s):

    if s <= 512:
        return 16

    if s <= 1024:
        return 8

    if s <= 2048:
        return 4

    return 1


def capture_graph(fn, ops):

    warm_stream = torch.cuda.Stream()

    warm_stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(warm_stream):

        for _ in range(10):
            fn()

    torch.cuda.current_stream().wait_stream(
        warm_stream
    )

    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph):

        outputs = [
            fn() for _ in range(ops)
        ]

    for _ in range(5):
        graph.replay()

    torch.cuda.synchronize()

    return graph, outputs


def measure_graph(graph, ops):

    samples = []

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for _ in range(30):

        start.record()

        graph.replay()

        end.record()

        end.synchronize()

        elapsed = (
            start.elapsed_time(end)
            * 1000.0 / ops
        )

        samples.append(elapsed)

    return statistics.median(samples)


# ============================================================
# 4. CSV 输出
# ============================================================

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


# ============================================================
# 5. 分发边界与成熟算子性能对比
# ============================================================

@torch.inference_mode()
def compare():

    torch.manual_seed(42)

    torch.backends.cuda.matmul.allow_tf32 = False

    raw_rows = []
    summary_rows = []

    lengths = sorted(
        set(STANDARD_LENGTHS + BOUNDARY_LENGTHS)
    )

    for s in lengths:

        print(f"\n========== S={s} ==========")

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
            "final": lambda: extension.prefill_attention_final(
                q, k, v, True
            )
        }

        # 分发边界：比较所有实际参与分发的配置

        if s in BOUNDARY_LENGTHS:

            for name, config_id in CONFIGS.items():

                operators[f"config_{name}"] = (
                    lambda cid=config_id:
                    extension.prefill_attention_tune(
                        q, k, v,
                        causal=True,
                        config_id=cid
                    )
                )

        # 标准测试形状：复测成熟算子

        if s in STANDARD_LENGTHS:

            operators["pytorch_sdpa"] = (
                lambda: F.scaled_dot_product_attention(
                    q, k, v,
                    is_causal=True,
                    enable_gqa=True
                )
            )

            # FlashInfer 原生布局
            # 布局转换不计入算子耗时

            q_nhd = q[0].transpose(0, 1).contiguous()

            k_hnd = k[0].contiguous()
            v_hnd = v[0].contiguous()

            operators["flashinfer_native"] = (
                lambda: flashinfer.single_prefill_with_kv_cache(
                    q_nhd,
                    k_hnd,
                    v_hnd,
                    causal=True,
                    kv_layout="HND",
                    sm_scale=0.125
                )
            )

            # BHSD 接口口径
            # 将必要的布局转换计入耗时

            def flashinfer_bhsd():

                q_input = (
                    q[0]
                    .transpose(0, 1)
                    .contiguous()
                )

                output = (
                    flashinfer.single_prefill_with_kv_cache(
                        q_input,
                        k[0],
                        v[0],
                        causal=True,
                        kv_layout="HND",
                        sm_scale=0.125
                    )
                )

                return (
                    output.transpose(0, 1)
                    .unsqueeze(0)
                    .contiguous()
                )

            operators["flashinfer_bhsd"] = flashinfer_bhsd

        # 先验证输出，再执行性能测试

        reference = operators["final"]()

        errors = {}

        for name, fn in operators.items():

            output = fn()

            if name == "flashinfer_native":

                output = (
                    output.transpose(0, 1)
                    .unsqueeze(0)
                )

            torch.testing.assert_close(
                output,
                reference,
                atol=3e-3,
                rtol=3e-3
            )

            errors[name] = (
                output.float() - reference.float()
            ).abs().max().item()

        ops = graph_ops(s)

        graphs = {
            name: capture_graph(fn, ops)
            for name, fn in operators.items()
        }

        names = list(operators)

        measurements = {
            name: [] for name in names
        }

        # 三轮测试，轮换测试顺序

        for round_id in range(3):

            order = (
                names[round_id % len(names):]
                + names[:round_id % len(names)]
            )

            for name in order:

                graph, outputs = graphs[name]

                elapsed = measure_graph(graph, ops)

                measurements[name].append(elapsed)

                raw_rows.append({
                    "gpu": torch.cuda.get_device_name(),
                    "torch_version": torch.__version__,
                    "flashinfer_version": flashinfer.__version__,
                    "S": s,
                    "implementation": name,
                    "expected_config": expected_config(s),
                    "mode": "warm_graph",
                    "round": round_id + 1,
                    "graph_ops": ops,
                    "graph_samples": 30,
                    "us": elapsed,
                    "max_abs_error_vs_final": errors[name],
                    "status": "PASS",
                })

        final_us = statistics.median(
            measurements["final"]
        )

        for name, values in measurements.items():

            elapsed = statistics.median(values)

            summary_rows.append({
                "gpu": torch.cuda.get_device_name(),
                "S": s,
                "implementation": name,
                "expected_config": expected_config(s),
                "mode": "warm_graph",
                "graph_ops": ops,
                "rounds": 3,
                "median_us": elapsed,
                "min_round_us": min(values),
                "max_round_us": max(values),
                "ratio_vs_final": elapsed / final_us,
                "max_abs_error_vs_final": errors[name],
                "status": "PASS",
            })

            print(
                f"{name:22s} | "
                f"{elapsed:10.3f} us"
            )

        del graphs

        torch.cuda.synchronize()

    write_csv(
        "prefill_attention_final_compare_raw.csv",
        raw_rows
    )

    write_csv(
        "prefill_attention_final_compare_summary.csv",
        summary_rows
    )

    print("ALL FINAL COMPARISON TESTS PASSED")


if __name__ == "__main__":

    mode = sys.argv[1]

    if mode in ("full", "profile"):
        run_existing(mode)

    elif mode == "compare":
        compare()

    else:
        raise ValueError(mode)
