"""
CUDA Graphs for a TensorRT engine: record one enqueue (execute_async_v3) and replay it with a single launch call.

A normal enqueue launches every kernel from the CPU. A graph stores the whole sequence, so a replay is one call and
the GPU does not wait for the CPU between kernels. The graph has buffer addresses and shapes baked in: new inputs
must be written into the same input buffer, and every batch size needs its own graph.

Measured per iteration, starting from an idle stream:
  launch  wall clock around the enqueue / replay call only (CPU cost of submitting the work)
  gpu     CUDA events right before and after it on the engine's stream. This includes time in which the GPU
          waits for the CPU to launch the next kernel, which is what a graph removes.
  wall    wall clock from the call until the stream is idle (what an application waits)

Usage (inside the container, from /workspace/proj):
  python scripts/bench_cuda_graph.py
  python scripts/bench_cuda_graph.py --engine models/yolo11n_int8.engine --batches 1 4 8
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import tensorrt as trt
import torch

from bench import append_csv, gpu_telemetry, summarize
from bench_trt import TRT_TO_TORCH, execute, io_names, load_engine, set_shape


class EngineRunner:
    """An engine at one batch size with fixed I/O buffers and its own stream and context.
    Write the input into d_in, then call enqueue() or, after capture(), replay()."""

    def __init__(self, engine, batch, imgsz=640):
        in_name, out_name = io_names(engine)
        max_batch = engine.get_tensor_profile_shape(in_name, 0)[2][0]
        assert batch <= max_batch, f"batch {batch}: engine profile max is {max_batch}"
        self.engine = engine  # the context is only valid while the engine is alive
        self.ctx = engine.create_execution_context()
        set_shape(self.ctx, in_name, (batch, 3, imgsz, imgsz))
        self.d_in = torch.zeros(batch, 3, imgsz, imgsz, device="cuda",
                                dtype=TRT_TO_TORCH[engine.get_tensor_dtype(in_name)])
        self.d_out = torch.zeros(tuple(self.ctx.get_tensor_shape(out_name)), device="cuda",
                                 dtype=TRT_TO_TORCH[engine.get_tensor_dtype(out_name)])
        self.ctx.set_tensor_address(in_name, self.d_in.data_ptr())
        self.ctx.set_tensor_address(out_name, self.d_out.data_ptr())
        self.stream = torch.cuda.Stream()
        self.graph = None
        torch.cuda.synchronize()  # buffers were zeroed on the default stream

    def enqueue(self):
        execute(self.ctx, self.stream.cuda_stream)

    def capture(self):
        # Run normally first: one-time setup must not end up inside the graph.
        for _ in range(3):
            self.enqueue()
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self.stream):
            graph.capture_begin()
            try:
                self.enqueue()  # recorded, not executed
            finally:
                graph.capture_end()
        self.graph = graph

    def replay(self):
        # PyTorch replays on the current stream, whichever stream the graph was captured on
        with torch.cuda.stream(self.stream):
            self.graph.replay()


def max_diff(got, expected):
    # nan and inf count as an infinite difference: max(0.0, nan) is 0.0 in Python, which would hide them
    return float(torch.nan_to_num((got - expected).abs(), nan=float("inf"), posinf=float("inf")).max())


def verify(runner, inputs=3):
    """Largest |graph - enqueue| output difference over several inputs. The input buffer is overwritten each time,
    so a graph that had captured old data instead of the buffer address would be caught. Another input runs right
    before each replay: otherwise a graph that is missing kernels could pass on intermediate results left over from
    the enqueue it is compared with."""
    def load(seed):
        gen = torch.Generator(runner.d_in.device).manual_seed(seed)
        runner.d_in.copy_(torch.rand(runner.d_in.shape, device=runner.d_in.device, generator=gen))

    worst, previous = 0.0, None
    with torch.cuda.stream(runner.stream):
        for seed in range(inputs):
            load(seed)
            runner.enqueue()
            expected = runner.d_out.clone()
            load(1000 + seed)
            runner.enqueue()
            load(seed)
            runner.d_out.zero_()  # a replay that does nothing must not pass
            runner.replay()
            got = runner.d_out.clone()
            assert expected.isfinite().all(), "engine output contains nan or inf"
            assert expected.abs().max() > 0, "engine output is all zeros, the comparison would be meaningless"
            assert previous is None or not torch.equal(expected, previous), "output does not depend on the input"
            previous = expected
            worst = max(worst, max_diff(got, expected))
    return worst


def time_launches(runner, fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    launch, gpu, wall = [], [], []
    for _ in range(iters):
        start.record()
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        end.record()
        runner.stream.synchronize()
        t2 = time.perf_counter()
        launch.append((t1 - t0) * 1000.0)
        gpu.append(start.elapsed_time(end))
        wall.append((t2 - t0) * 1000.0)
    return {"launch": launch, "gpu": gpu, "wall": wall}


def bench(runner, warmup, iters, rounds):
    modes = {"enqueue": runner.enqueue, "graph": runner.replay}
    times = {m: {"launch": [], "gpu": [], "wall": []} for m in modes}
    with torch.cuda.stream(runner.stream):
        for fn in modes.values():
            time_launches(runner, fn, warmup)
        # Alternate between the modes so that clock and temperature drift affects both equally
        for _ in range(rounds):
            for mode, fn in modes.items():
                time_launches(runner, fn, 5)
                for key, values in time_launches(runner, fn, max(1, iters // rounds)).items():
                    times[mode][key] += values
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", default="models/yolo11n_fp16.engine")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--rounds", type=int, default=10, help="blocks the iterations are split into")
    p.add_argument("--tolerance", type=float, default=0.0, help="largest accepted output difference, graph vs. enqueue")
    p.add_argument("--out", default="results/bench_cuda_graph.csv")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA not available: did you run the container with --gpus all?"

    path = Path(args.engine)
    engine = load_engine(path)
    rows = []
    for batch in args.batches:
        runner = EngineRunner(engine, batch, args.imgsz)
        t0 = time.perf_counter()
        runner.capture()
        capture_ms = (time.perf_counter() - t0) * 1000.0
        diff = verify(runner)
        print(f"batch {batch}: captured in {capture_ms:.0f} ms, max output difference graph vs. enqueue: {diff}")
        if diff > args.tolerance:
            raise SystemExit(f"graph output differs by {diff} (tolerance {args.tolerance}), not benchmarking it")

        tele = gpu_telemetry()
        for mode, times in bench(runner, args.warmup, args.iters, args.rounds).items():
            row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "model": path.stem,
                "tensorrt": trt.__version__,
                "gpu": torch.cuda.get_device_name(0),
                "imgsz": args.imgsz,
                "batch": batch,
                "mode": mode,
                "iters": len(times["gpu"]),
                "max_output_diff": diff,
            }
            for key, values in times.items():
                s = summarize(values)
                row.update({f"{key}_{q}": s[q] for q in ("mean_ms", "p50_ms", "p99_ms")})
            row.update(tele)
            append_csv(Path(args.out), row)
            rows.append(row)
        del runner  # free this batch size's buffers and context

    print(f"\n{'mode':<8}{'batch':>6}{'launch p50':>12}{'p99':>8}{'gpu p50':>10}{'p99':>8}{'wall p50':>10}{'p99':>8}  (ms)")
    for r in rows:
        print(f"{r['mode']:<8}{r['batch']:>6}{r['launch_p50_ms']:>12}{r['launch_p99_ms']:>8}{r['gpu_p50_ms']:>10}"
              f"{r['gpu_p99_ms']:>8}{r['wall_p50_ms']:>10}{r['wall_p99_ms']:>8}")
    print(f"\nAppended {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
