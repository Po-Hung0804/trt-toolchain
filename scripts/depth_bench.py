"""
Latency of Depth Anything V2 Small in PyTorch or TensorRT, timed with the helpers of bench.py and
bench_trt.py so the method matches the YOLO results. Both backends append to one CSV.

PyTorch baseline: SDPA attention, cudnn.benchmark on, no torch.compile. PyTorch picks the kernel by
type: flash attention for FP16, the memory-efficient one for FP32/TF32 (flash has no FP32 version), so
the gap between the two rows is not precision alone.
    tf32  FP32 weights, TF32 allowed for matmul and conv, the same freedom TensorRT TF32 has
    fp16  weights converted with .half(); FP32 in and out, like the TensorRT engines

Usage (inside the container, from /workspace/proj):
    python scripts/depth_bench.py --precision tf32
    python scripts/depth_bench.py --precision fp16 --engine models/depth_anything_v2_small_fp16.engine
"""

import argparse
from datetime import datetime
from pathlib import Path

import torch

from bench import append_csv, bench_pure, gpu_telemetry, summarize
from depth_common import IMGSZ, MODEL_DIR, load_model, set_tf32


def torch_variant(model_dir, precision, attn="sdpa"):
    """FP32 in, FP32 out callable. Set TF32 separately: it is a process-wide switch."""
    net = load_model(model_dir, attn).cuda()
    if precision == "fp16":
        net = net.half()
        return lambda x: net(x.half()).float()
    return net


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", help="TensorRT engine; without it PyTorch is measured")
    p.add_argument("--precision", required=True, help="PyTorch: fp32 / tf32 / fp16. Engine: label for the CSV")
    p.add_argument("--model", default=MODEL_DIR)
    p.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa", help="PyTorch attention implementation")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--run-id", default="", help="set by depth_pipeline.py; ties the rows of one run together")
    p.add_argument("--out", default="results/bench_depth.csv")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA not available: did you run the container with --gpus all?"

    common = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": Path(args.model).name,
        "backend": "tensorrt" if args.engine else "pytorch",
        "precision": args.precision,
        "attention": "" if args.engine else args.attn,
        "imgsz": IMGSZ,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        # filled for engines only; kept in every row because both backends share the CSV
        "tensorrt": "", "engine_layers": "", "engine_mb": "", "activation_mb": "", "calib_images": "",
        "run_id": args.run_id,
        "iters": args.iters,
    }

    if args.engine:
        import tensorrt as trt

        from bench_trt import bench_batch, calib_images, io_names, load_engine

        path = Path(args.engine)
        engine = load_engine(path)
        in_name, out_name = io_names(engine)
        max_batch = engine.get_tensor_profile_shape(in_name, 0)[2][0]
        assert max(args.batches) <= max_batch, f"engine was built for batches up to {max_batch}"
        ctx = engine.create_execution_context()
        act_bytes = getattr(engine, "device_memory_size_v2", None) or engine.device_memory_size
        common.update(
            tensorrt=trt.__version__,
            engine_layers=engine.num_layers,
            engine_mb=round(path.stat().st_size / 2**20, 1),
            activation_mb=round(act_bytes / 2**20, 1),
            calib_images=calib_images(path),
        )

        def measure(batch):
            pure, io = bench_batch(engine, ctx, in_name, out_name, batch, IMGSZ, args.warmup, args.iters)
            return {"pure": pure, "io": io}
    else:
        assert args.precision in ("fp32", "tf32", "fp16"), "PyTorch precision must be fp32, tf32 or fp16"
        torch.backends.cudnn.benchmark = True  # as in bench.py
        set_tf32(args.precision != "fp32")
        net = torch_variant(args.model, args.precision, args.attn)

        def measure(batch):
            return {"pure": bench_pure(net, batch, IMGSZ, args.warmup, args.iters)[0]}

    rows = []
    for batch in args.batches:
        tele = gpu_telemetry()
        tele.pop("sm_clock_mhz")  # reads 180 MHz here even under full load, so it says nothing
        for mode, times in measure(batch).items():
            stats = summarize(times)
            row = {**common, "mode": mode, "batch": batch, **stats,
                   "fps": round(batch * 1000.0 / stats["mean_ms"], 1), **tele}
            append_csv(Path(args.out), row)
            rows.append(row)

    print(f"\n{common['backend']} {args.precision}")
    print(f"{'mode':<5} {'batch':>5} {'p50':>8} {'p99':>8} {'max':>8} {'fps':>8} {'temp':>5}")
    for r in rows:
        print(f"{r['mode']:<5} {r['batch']:>5} {r['p50_ms']:>8} {r['p99_ms']:>8} "
              f"{r['max_ms']:>8} {r['fps']:>8} {str(r['gpu_temp_c']):>5}")
    print(f"\nAppended {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
