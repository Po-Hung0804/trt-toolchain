"""
Profile the GPU pipeline (upload, GPU pre-processing, inference, download) with Nsight Systems.

For each workload this starts itself under `nsys profile`, with one NVTX range per frame and per stage, exports the
trace to SQLite and prints a summary with parse_nsight.py.
  pytorch     PyTorch model, FP32, one launch per kernel
  trt         TensorRT engine, normal enqueue
  trt-graph   the same engine replayed as a CUDA graph

Under WSL2 nsys records CUDA API calls, NVTX and GPU timestamps of every kernel, also inside CUDA graphs. CPU sampling
is not available (no perf events), so it is turned off. Tracing slows down kernel launches: use bench_*.py for
latency numbers and this for where the time goes.

Usage (inside the container, from /workspace/proj):
  python scripts/profile_nsight.py
  python scripts/profile_nsight.py --workloads trt trt-graph --batch 8
The .nsys-rep files in data/nsight/ open in the Nsight Systems GUI.
"""
import argparse
import subprocess
import sys
from pathlib import Path

WORKLOADS = ["pytorch", "trt", "trt-graph"]


class TorchRunner:
    # same attributes as EngineRunner, for the PyTorch model
    def __init__(self, weights, batch, imgsz):
        import torch
        from ultralytics import YOLO

        torch.backends.cudnn.benchmark = True  # as in bench.py
        yolo = YOLO(weights)
        yolo.fuse()
        self.net = yolo.model.to("cuda").eval().float()
        self.stream = torch.cuda.Stream()
        self.d_in = torch.zeros(batch, 3, imgsz, imgsz, device="cuda")
        torch.cuda.synchronize()
        self.infer()
        self.stream.synchronize()

    def infer(self):
        import torch

        with torch.inference_mode(), torch.cuda.stream(self.stream):
            self.d_out = self.net(self.d_in)[0]


def run_workload(args, workload):
    import torch
    from torch.cuda import nvtx

    from bench_cuda_graph import EngineRunner
    from bench_e2e import Pipeline
    from bench_trt import load_engine
    from preprocess_gpu import load_image, pick_images

    images = [load_image(path, size=args.source_size) for path in pick_images(args.images, max(8, args.batch))]
    if workload == "pytorch":
        runner = TorchRunner(args.weights, args.batch, args.imgsz)
        infer = runner.infer
    else:
        runner = EngineRunner(load_engine(Path(args.engine)), args.batch, args.imgsz)
        infer = runner.enqueue
        if workload == "trt-graph":
            runner.capture()
            infer = runner.replay

    pipe = Pipeline(runner, infer, "gpu", images)
    with torch.cuda.stream(runner.stream), torch.inference_mode():
        for i in range(args.warmup + args.frames):
            batch = [images[(i + k) % len(images)] for k in range(args.batch)]
            if i < args.warmup:
                pipe.run(batch)
                continue
            nvtx.range_push("frame")
            for name, fn in pipe.stages:
                nvtx.range_push(name)
                fn(batch)
                nvtx.range_pop()
            nvtx.range_push("sync")  # the CPU waits here for the GPU to finish
            runner.stream.synchronize()
            nvtx.range_pop()
            nvtx.range_pop()


def profile(args, workload):
    out = Path(args.out_dir) / f"{workload}_b{args.batch}"
    out.parent.mkdir(parents=True, exist_ok=True)
    rep, db = out.with_suffix(".nsys-rep"), out.with_suffix(".sqlite")
    child = [sys.executable, __file__, "--run", workload]
    for name in ("engine", "weights", "imgsz", "batch", "images", "warmup", "frames"):
        child += [f"--{name.replace('_', '-')}", str(getattr(args, name))]
    if args.source_size:
        child += ["--source-size", *map(str, args.source_size)]
    subprocess.run(["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                    f"--cuda-graph-trace={args.graph_trace}", "--force-overwrite=true", f"--output={rep}", *child],
                   check=True)
    subprocess.run(["nsys", "export", "--type=sqlite", "--force-overwrite=true", "--quiet=true", f"--output={db}", str(rep)],
                   check=True)
    return db


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    p.add_argument("--engine", default="models/yolo11n_fp16.engine")
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--images", default="data/coco/splits/eval.txt", help="txt file listing images")
    p.add_argument("--source-size", type=int, nargs=2, metavar=("W", "H"),
                   help="scale and crop sources to this frame size, e.g. 1920 1080 (default: COCO size)")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--frames", type=int, default=50)
    p.add_argument("--graph-trace", choices=["node", "graph"], default="node",
                   help="node records every kernel inside a CUDA graph; graph records each replay as one block")
    p.add_argument("--out-dir", default="data/nsight", help="where the traces go (tens of MB)")
    p.add_argument("--out", default="results/nsight_summary.csv")
    p.add_argument("--run", choices=WORKLOADS, help=argparse.SUPPRESS)  # set when running under nsys
    args = p.parse_args()

    if args.run:
        run_workload(args, args.run)
        return

    import parse_nsight

    traces = [profile(args, workload) for workload in args.workloads]
    summaries = [parse_nsight.summarize(db) for db in traces]
    for s in summaries:
        # nsys can drop events when its buffers overflow; a partial trace would give wrong averages
        assert s["frames"] == args.frames, f"{s['trace']}: {s['frames']} of {args.frames} frames in the trace"
    parse_nsight.report(summaries)
    parse_nsight.write_csv(summaries, args.out)


if __name__ == "__main__":
    main()
