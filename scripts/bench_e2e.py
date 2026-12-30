"""
End-to-end latency from decoded uint8 BGR images in host memory to the raw model output in host memory.
JPEG decoding and NMS are not included.

Where the pre-processing runs:
  cpu      OpenCV letterbox + float32 conversion on the CPU, upload of the finished float32 tensor
  hybrid   OpenCV letterbox on the CPU, upload as uint8, conversion on the GPU (what Ultralytics predict() does)
  gpu      upload of the original image, everything on the GPU (preprocess_gpu.py)

CPU letterboxing runs the images of a batch in parallel on a thread pool (--cpu-workers).

Stages: preprocess_cpu, upload (copy into pinned memory + transfer), preprocess_gpu, inference, download.

Two separate passes, because measuring stages changes the total:
  total    wall clock around the whole request, one synchronization at the very end. Use this for latency.
  stages   the stream is synchronized after every stage. *_ms columns are wall clock including launch and
           synchronization; *_gpu_ms columns are CUDA events around the same work. The stages add up to more than
           the total, since CPU and GPU can no longer overlap.

Usage (inside the container, from /workspace/proj):
  python scripts/bench_e2e.py
  python scripts/bench_e2e.py --source-size 1920 1080    # Full HD frames instead of COCO's 640 px
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from bench import append_csv, gpu_telemetry, summarize
from bench_cuda_graph import EngineRunner
from preprocess_gpu import letterbox_into, load_image, pick_images, preprocess_cpu_into
from quantize_int8 import letterbox

# Largest accepted class-score difference to the reference. The GPU letterbox reached 0.044 on 300 COCO images at four
# source sizes; a disabled stage gives several tenths or more.
SCORE_TOLERANCE = 0.1
# From a sweep over 1, 2, 4 and 8 workers at batch 8. cpu: 8 was fastest or tied with 4 every time. hybrid: 4 was
# fastest in most sweeps, but the gain over 1 worker is small and was not consistent.
DEFAULT_WORKERS = {"cpu": 8, "hybrid": 4}
STAGES = ["preprocess_cpu", "upload", "preprocess_gpu", "inference", "download"]


class Pipeline:
    """Splits one request into stages. The runner provides d_in, d_out and stream; infer() fills d_out from d_in.
    All methods must be called inside torch.cuda.stream(runner.stream)."""

    def __init__(self, runner, infer, preprocess, images, workers=1):
        self.runner, self.infer = runner, infer
        batch, _, size, _ = runner.d_in.shape
        self.workers = min(workers, batch)  # a single image is not split, so a pool would only add overhead
        self.pool = ThreadPoolExecutor(self.workers) if self.workers > 1 else None
        self.d_u8 = None
        pinned = lambda shape, dtype: torch.empty(shape, dtype=dtype, pin_memory=True)  # noqa: E731
        self.h_out = pinned(runner.d_out.shape, runner.d_out.dtype)

        # The host buffers are pinned, so transfers can run asynchronously. NumPy views share their memory.
        if preprocess == "cpu":
            self.h_in = pinned(runner.d_in.shape, torch.float32)
            first = [("preprocess_cpu", self.letterbox_float), ("upload", self.upload_float)]
        elif preprocess == "hybrid":
            self.h_in = pinned((batch, size, size, 3), torch.uint8)
            self.d_u8 = torch.empty(self.h_in.shape, dtype=torch.uint8, device="cuda")
            first = [("preprocess_cpu", self.letterbox_u8), ("upload", self.upload_u8),
                     ("preprocess_gpu", self.convert_gpu)]
        else:
            self.h_in = pinned((batch, max(im.size for im in images)), torch.uint8)
            self.d_u8 = torch.empty(self.h_in.shape, dtype=torch.uint8, device="cuda")
            first = [("upload", self.upload_raw), ("preprocess_gpu", self.letterbox_gpu)]
        self.n_in = self.h_in.numpy()
        self.stages = first + [("inference", self.inference), ("download", self.download)]

    def for_each(self, fn, images):
        # OpenCV and NumPy release the GIL for the heavy parts. list() waits and re-raises exceptions.
        list((self.pool.map if self.pool else map)(fn, range(len(images)), images))

    def letterbox_float(self, images):
        self.for_each(lambda k, img: preprocess_cpu_into(self.n_in[k], img), images)

    def upload_float(self, images):
        self.runner.d_in.copy_(self.h_in, non_blocking=True)

    def letterbox_u8(self, images):
        def one(k, img):
            self.n_in[k] = letterbox(img, self.n_in.shape[1])

        self.for_each(one, images)

    def upload_u8(self, images):
        self.d_u8.copy_(self.h_in, non_blocking=True)

    def convert_gpu(self, images):
        self.runner.d_in.copy_(self.d_u8.permute(0, 3, 1, 2).flip(1).float().div_(255))

    def upload_raw(self, images):
        for k, img in enumerate(images):
            # PyTorch's copy is multi-threaded, like OpenCV; NumPy's takes 2-3x as long on large frames
            self.h_in[k, : img.size].copy_(torch.from_numpy(img).view(-1))
            self.d_u8[k, : img.size].copy_(self.h_in[k, : img.size], non_blocking=True)

    def letterbox_gpu(self, images):
        for k, img in enumerate(images):
            letterbox_into(self.runner.d_in[k], self.d_u8[k, : img.size].view(img.shape))

    def inference(self, images):
        self.infer()

    def download(self, images):
        self.h_out.copy_(self.runner.d_out, non_blocking=True)

    def run(self, images):
        for _, fn in self.stages:
            fn(images)
        self.runner.stream.synchronize()


    def poison(self):
        # Overwrite every buffer, so that a stage that does nothing cannot pass on results of an earlier run
        self.runner.stream.synchronize()
        for buf in (self.h_in, self.d_u8, self.runner.d_in, self.runner.d_out, self.h_out):
            if buf is not None:
                buf.fill_(7)
        self.runner.stream.synchronize()


def class_scores(output):
    # Best score of each class in each image. Single anchors are no use for a comparison: one gray level of input
    # difference can move an object's score from one anchor to its neighbor. Rows 0-3 are boxes, the rest scores.
    return output[:, 4:].amax(-1)


def reference_scores(runner, images):
    # Class scores without using Pipeline: CPU pre-processing, blocking copies, normal enqueue
    size = runner.d_in.shape[-1]
    x = np.stack([preprocess_cpu_into(np.empty((3, size, size), np.float32), img) for img in images])
    runner.d_in.copy_(torch.from_numpy(x))
    runner.enqueue()
    runner.stream.synchronize()
    return class_scores(runner.d_out.cpu())


def check_pipelines(pipes, requests, reference, tolerance=SCORE_TOLERANCE, count=4):
    """Compare every pipeline with the reference and exit if one is wrong; otherwise a stage that does nothing would
    just look fast. The scores are not identical, since GPU and CPU letterbox differ by up to one gray level."""
    # Use the requests whose images all show a clear object: on an empty image a wrong pipeline could look right
    checks = [(images, reference(images)) for images in requests]
    checks = sorted(checks, key=lambda c: float(c[1].amax(1).min()), reverse=True)[:count]
    assert checks[0][1].amax(1).min() > 2 * tolerance, "no request shows a clear object in every image"
    failed = []
    for key, pipe in pipes.items():
        diff = 0.0
        for images, e in checks:
            pipe.poison()
            pipe.run(images)
            diff = max(diff, float(torch.nan_to_num((class_scores(pipe.h_out) - e).abs(), nan=float("inf")).max()))
        print(f"check {'/'.join(key):<15} largest class-score difference to the reference: {diff:.4f}")
        if diff > tolerance:
            failed.append("/".join(key))
    if failed:
        raise SystemExit(f"wrong output (tolerance {tolerance}): {', '.join(failed)}. Not benchmarking.")


def compare_modes(rounds, min_gain=0.05, min_wins=0.9):
    """rounds: {mode: [p50 of each round]}. Returns the fastest mode and the modes too close to it to rank: less
    than 5% slower, or slower in fewer than 90% of the rounds (the modes alternate, so rounds are comparable)."""
    best = min(rounds, key=lambda m: np.median(rounds[m]))
    a = np.array(rounds[best])
    close = []
    for mode, values in rounds.items():
        b = np.array(values)
        if mode != best and (np.median(b) < np.median(a) * (1 + min_gain) or np.mean(b > a) < min_wins):
            close.append(mode)
    return best, close


def time_total(pipe, batches, iters):
    times = []
    for i in range(iters):
        images = batches[i % len(batches)]
        t0 = time.perf_counter()
        pipe.run(images)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def time_stages(pipe, batches, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    wall = {name: [] for name, _ in pipe.stages}
    gpu = {name: [] for name, _ in pipe.stages if name != "preprocess_cpu"}
    for i in range(iters):
        images = batches[i % len(batches)]
        for name, fn in pipe.stages:
            t0 = time.perf_counter()
            if name in gpu:
                start.record()
            fn(images)
            if name in gpu:
                end.record()
                pipe.runner.stream.synchronize()
            wall[name].append((time.perf_counter() - t0) * 1000.0)
            if name in gpu:
                gpu[name].append(start.elapsed_time(end))
    return wall, gpu


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", default="models/yolo11n_fp16.engine")
    p.add_argument("--preprocess", nargs="+", choices=["cpu", "hybrid", "gpu"], default=["cpu", "hybrid", "gpu"])
    p.add_argument("--inference", nargs="+", choices=["enqueue", "graph"], default=["enqueue", "graph"],
                   help="normal TensorRT enqueue and/or CUDA graph replay")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    p.add_argument("--images", default="data/coco/splits/eval.txt", help="txt file listing images")
    p.add_argument("--num-images", type=int, default=32, help="images to cycle through, decoded beforehand")
    p.add_argument("--source-size", type=int, nargs=2, metavar=("W", "H"),
                   help="scale and crop sources to this frame size, e.g. 1920 1080 (default: COCO size)")
    p.add_argument("--cpu-workers", type=int,
                   help=f"images letterboxed in parallel, at most the batch size (default: {DEFAULT_WORKERS})")
    p.add_argument("--cv-threads", type=int, default=0, help="OpenCV threads (0 = its default, all cores)")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--iters", type=int, default=1000, help="for each of the two passes")
    p.add_argument("--rounds", type=int, default=10, help="blocks the iterations are split into")
    p.add_argument("--out", default="results/bench_e2e.csv")
    args = p.parse_args()

    import cv2

    from bench_trt import load_engine

    assert torch.cuda.is_available(), "CUDA not available: did you run the container with --gpus all?"
    if args.cv_threads:
        cv2.setNumThreads(args.cv_threads)

    images = [load_image(path, size=args.source_size) for path in pick_images(args.images, args.num_images)]
    path = Path(args.engine)
    engine = load_engine(path)
    rows, verdicts = [], []
    for batch in args.batches:
        # Every request takes the next `batch` images; starting at each image keeps the mix the same for all sizes
        requests = [[images[(i + k) % len(images)] for k in range(batch)] for i in range(len(images))]
        runner = EngineRunner(engine, batch, args.imgsz)
        if "graph" in args.inference:
            runner.capture()
        infer = {"enqueue": runner.enqueue, "graph": runner.replay}
        workers = {m: args.cpu_workers or DEFAULT_WORKERS.get(m, 1) for m in args.preprocess}
        pipes = {(pre, inf): Pipeline(runner, infer[inf], pre, images, workers[pre])
                 for pre in args.preprocess for inf in args.inference}
        total = {key: [] for key in pipes}
        round_p50 = {key: [] for key in pipes}
        wall = {key: {} for key in pipes}
        gpu = {key: {} for key in pipes}

        with torch.cuda.stream(runner.stream):
            print(f"batch {batch}")
            check_pipelines(pipes, requests, lambda req: reference_scores(runner, req))
            for pipe in pipes.values():
                time_total(pipe, requests, args.warmup)

            tele = gpu_telemetry()
            n = max(1, args.iters // args.rounds)
            # Alternate between the pipelines so that clock and temperature drift affects all of them equally
            for i in range(args.rounds):
                for key, pipe in list(pipes.items())[:: -1 if i % 2 else 1]:
                    time_total(pipe, requests, 5)
                    times = time_total(pipe, requests, n)
                    total[key] += times
                    round_p50[key].append(float(np.median(times)))
                    for acc, new in zip((wall[key], gpu[key]), time_stages(pipe, requests, n)):
                        for name, values in new.items():
                            acc.setdefault(name, []).extend(values)

        for (pre, inf), times in total.items():
            stats = summarize(times)
            row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "model": path.stem,
                "gpu": torch.cuda.get_device_name(0),
                "imgsz": args.imgsz,
                "source": "x".join(map(str, args.source_size)) if args.source_size else "native",
                "frame_mb": round(float(np.mean([im.nbytes for im in images])) / 1e6, 2),
                "cpu_workers": pipes[pre, inf].workers if pre != "gpu" else "",
                "cv_threads": cv2.getNumThreads(),
                "batch": batch,
                "preprocess": pre,
                "inference": inf,
                "iters": len(times),
                **{f"total_{k}": v for k, v in stats.items()},
                "fps": round(batch * 1000.0 / stats["mean_ms"], 1),
            }
            for name in STAGES:
                for suffix, acc in (("ms", wall), ("gpu_ms", gpu)):
                    values = acc[pre, inf].get(name)
                    if name == "preprocess_cpu" and suffix == "gpu_ms":
                        continue
                    row[f"{name}_{suffix}"] = round(float(np.median(values)), 3) if values else ""
            row.update(tele)
            append_csv(Path(args.out), row)
            rows.append(row)
        for inf in args.inference:
            best, close = compare_modes({pre: round_p50[pre, inf] for pre in args.preprocess})
            verdicts.append(f"batch {batch} {inf}: fastest {best}" +
                            (f", too close to rank: {', '.join(close)}" if close else ""))
        del pipes, pipe, infer, runner  # free this batch size's buffers and context

    print("\ntotal: wall clock, one sync at the end | stages: median wall clock with a sync after each stage (ms)")
    print(f"{'batch':>5} {'preproc':<8}{'infer':<8}{'p50':>8}{'p99':>8}{'fps':>8} |" + "".join(f"{s:>15}" for s in STAGES))
    for r in rows:
        print(f"{r['batch']:>5} {r['preprocess']:<8}{r['inference']:<8}{r['total_p50_ms']:>8}{r['total_p99_ms']:>8}"
              f"{r['fps']:>8} |" + "".join(f"{r[f'{s}_ms']:>15}" for s in STAGES))
    print("\n" + "\n".join(verdicts))
    print(f"\nAppended {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
