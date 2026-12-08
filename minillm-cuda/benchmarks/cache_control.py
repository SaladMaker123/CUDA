import statistics
import torch


MIB = 1024 * 1024

MODES = (
    "warm_event",
    "warm_graph",
    "cold_event",
)


class L2CacheEvictor:

    def __init__(self, flush_mib=192):

        if flush_mib <= 0:
            raise ValueError("flush_mib must be positive")

        self.flush_mib = flush_mib
        self.bytes = flush_mib * MIB

        self.buffer = torch.empty(
            self.bytes // 4,
            device="cuda",
            dtype=torch.int32,
        )

        self.buffer.random_(0, 1 << 20)

    def evict(self):

        self.buffer.add_(1)


def make_events(count, stream):

    events = [
        (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        for _ in range(count)
    ]

    # Initialize events outside measurement
    for start, end in events:
        start.record(stream)
        end.record(stream)

    stream.synchronize()

    return events


def benchmark_event(
    fn,
    evictor=None,
    warmup=10,
    iterations=30,
):

    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()

    stream.wait_stream(current)

    events = make_events(iterations, stream)

    with torch.cuda.stream(stream):

        for _ in range(warmup):
            Y = fn()

        stream.synchronize()

        for start, end in events:

            # Cache eviction outside timing
            if evictor is not None:
                evictor.evict()

            start.record(stream)

            Y = fn()

            end.record(stream)

    stream.synchronize()

    times = [
        start.elapsed_time(end) * 1000.0
        for start, end in events
    ]

    return statistics.median(times)


def benchmark_graph(
    fn,
    warmup=10,
    graph_ops=16,
    samples=5,
):

    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()

    stream.wait_stream(current)

    events = make_events(samples, stream)

    with torch.cuda.stream(stream):

        for _ in range(warmup):
            Y = fn()

        stream.synchronize()

        graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(
            graph,
            stream=stream,
        ):

            for _ in range(graph_ops):
                Y = fn()

        for _ in range(2):
            graph.replay()

        stream.synchronize()

        for start, end in events:

            start.record(stream)

            graph.replay()

            end.record(stream)

    stream.synchronize()

    times = [
        start.elapsed_time(end)
        * 1000.0 / graph_ops
        for start, end in events
    ]

    return statistics.median(times)


def benchmark(
    fn,
    mode,
    evictor=None,
    iterations=30,
):

    if mode == "warm_event":

        return benchmark_event(
            fn,
            iterations=iterations,
        )

    if mode == "warm_graph":

        return benchmark_graph(fn)

    if mode == "cold_event":

        if evictor is None:
            raise ValueError(
                "cold_event requires L2CacheEvictor"
            )

        return benchmark_event(
            fn,
            evictor=evictor,
            iterations=iterations,
        )

    raise ValueError(f"Unknown mode: {mode}")


def probe_cache(evictor):

    # 8 MiB input + 8 MiB output
    X = torch.randn(
        8 * MIB // 4,
        device="cuda",
        dtype=torch.float32,
    )

    Y = torch.empty_like(X)

    def run():
        return torch.add(X, 1.0, out=Y)

    warm = benchmark_event(
        run,
        iterations=30,
    )

    cold = benchmark_event(
        run,
        evictor=evictor,
        iterations=30,
    )

    print("\n========== L2 Cache Probe ==========")
    print("Working set: 16 MiB")
    print(f"Eviction buffer: {evictor.flush_mib} MiB")
    print(f"Warm latency: {warm:.3f} us")
    print(f"Cold latency: {cold:.3f} us")
    print(f"Cold / Warm: {cold / warm:.3f}x")
    print()

    return warm, cold
