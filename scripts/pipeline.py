"""
Run the whole toolchain with one command 
Pytorch baseline (latency + mAP)
Each steps calls the existing script, so they still work on their own. 
"""

import argparse
import subprocess
import sys
import time 

from datetime import datetime
from pathlib import Path 

SCRIPTS= Path(__file__).resolve().parent

class Runner:
    def __init__(self, dry_run):
        self.dry_run=dry_run
        # (name, seconds)
        self.steps=[]

    def run(self, name, script, *args):
        cmd = [sys.executable, str(SCRIPTS/script), *map(str, args)]
        print(f"\n=== {name} ===\n$ {' '.join(cmd[1:])}", flush=True) 
        if self.dry_run:
            return 
        t0= time.perf_counter()
        result=subprocess.run(cmd)
        secs=time.perf_counter() - t0
        self.steps.append((name, secs))
        if result.returncode != 0:
            sys.exit(f"\nstep failed: {name} (exit code {result.returncode})")

    def cool(self, seconds):
        if seconds > 0 and not self.dry_run:
            print(f"\ncooling down {seconds}s ...", flush=True)
            time.sleep(seconds)

def summarize(run_start, stem, batches):
    # build a markdown table from the rows this run append to the csvs
    import pandas as pd

    def load(path):
        p=Path(path)
        if not p.exists():
            return pd.DataFrame()
        df= pd.read_csv(p)
        return df[df["timestamp"] >= run_start]

    lat = pd.concat([load("results/baseline_pytorch.csv"), load("results/bench_tensorrt.csv")], ignore_index=True)
    acc = load("results/baseline_accuracy.csv")
    if lat.empty:
        return "no benchmark rows found for this run"
    lat = lat[lat["mode"] == "pure"]
 
    b_lo, b_hi = min(batches), max(batches)
    variants = list(dict.fromkeys(zip(lat["backend"], lat["precision"])))
    base = None
    rows = []
    for backend, precision in variants:
        v = lat[(lat["backend"] == backend) & (lat["precision"] == precision)]
        lo = v[v["batch"] == b_lo].iloc[-1]
        hi = v[v["batch"] == b_hi].iloc[-1]
        a = acc[(acc["backend"] == backend) & (acc["precision"] == precision)] if not acc.empty else acc
        m = f"{a.iloc[-1]['map50_95']:.4f}" if not a.empty else "–"
        if base is None:
            base = (lo["p50_ms"], hi["p50_ms"])
        name = "PyTorch" if backend == "pytorch" else f"TensorRT {precision.upper()}"
        rows.append(
            f"| {name} | {m} | {lo['p50_ms']:.2f} / {lo['p99_ms']:.2f} | {hi['p50_ms']:.2f} | "
            f"{hi['fps']:,.0f} | {base[0] / lo['p50_ms']:.2f}× | {base[1] / hi['p50_ms']:.2f}× |"
        )
 
    header = (
        f"## {stem} — {run_start}\n\n"
        f"| Variant | mAP50-95 | Batch {b_lo} p50 / p99 (ms) | Batch {b_hi} p50 (ms) | Batch {b_hi} FPS "
        f"| Speedup b{b_lo} | Speedup b{b_hi} |\n|---|---|---|---|---|---|---|"
    )
    return header + "\n" + "\n".join(rows) + "\n"

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--precisions", nargs="+", default=["tf32", "fp16", "int8"],
                   choices=["fp32", "tf32", "fp16", "int8"])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--subset", type=int, default=0,
                   help="random images for mAP; when set, the eval split is not used")
    p.add_argument("--images", default="data/coco/splits/eval.txt",
                   help="image list for mAP (used if the file exists and --subset is 0)")
    p.add_argument("--quant-method", choices=["entropy", "max"], default="entropy")
    p.add_argument("--num-calib", type=int, default=256)
    p.add_argument("--high-precision", choices=["fp16", "fp32"], default="fp16",
                   help="passed to quantize_int8.py")
    p.add_argument("--exclude", nargs="*", default=[], help="node-name regexes kept out of INT8")
    p.add_argument("--int8-tag", default="",
                   help="name for an INT8 experiment, e.g. hp32 -> files yolo11n_int8-hp32.*, row 'TensorRT INT8-HP32'")
    p.add_argument("--cooldown", type=int, default=30, help="seconds between benchmarks")
    p.add_argument("--skip-baseline", action="store_true", help="skip the PyTorch latency and mAP steps")
    p.add_argument("--skip-eval", action="store_true", help="skip all mAP steps")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
 
    run_start = datetime.now().isoformat(timespec="seconds")
    stem = Path(args.model).stem
    onnx = Path("models") / f"{stem}.onnx"
    batches = sorted(set(args.batches))
    profile = (batches[0], batches[len(batches) // 2], batches[-1])  # min, opt, max
    max_eval_batch = profile[2]
    r = Runner(args.dry_run)
 
    if args.subset == 0 and Path(args.images).exists():
        eval_set = ["--images", args.images]
        print(f"mAP on {args.images}")
    else:
        eval_set = ["--subset", args.subset]
        print(f"mAP on {'full val2017' if args.subset == 0 else f'{args.subset} random images'}")
        if "int8" in args.precisions and args.subset == 0:
            print("warning: no eval split, so INT8 calibration images are also in the mAP set "
                  "(run split_coco.py first)")
 
    if not args.skip_baseline:
        r.run("PyTorch latency", "bench.py", "--model", args.model, "--batches", *batches,
              "--iters", args.iters, "--no-e2e")
        if not args.skip_eval:
            r.run("PyTorch mAP", "eval.py", "--model", args.model, *eval_set, "--batch", max_eval_batch)
        r.cool(args.cooldown)
 
    r.run("ONNX export", "export_onnx.py", "--model", args.model)
 
    for prec in args.precisions:
        src = onnx
        label = prec  # what goes into file names and the CSV precision column
        if prec == "int8":
            label = f"int8-{args.int8_tag}" if args.int8_tag else "int8"
            src = Path("models") / f"{stem}_{label}.onnx"
            exclude = ["--exclude", *args.exclude] if args.exclude else []
            r.run(f"INT8 quantization ({label})", "quantize_int8.py", "--onnx", onnx, "--out", src,
                  "--method", args.quant_method, "--num-calib", args.num_calib,
                  "--high-precision", args.high_precision, *exclude)
        engine = Path("models") / f"{stem}_{label}.engine"
        r.run(f"build {label}", "build_engine.py", "--onnx", src, "--precision", prec,
              "--batch", *profile, "--out", engine)
        r.cool(args.cooldown)
        r.run(f"TensorRT {label} latency", "bench_trt.py", "--engine", engine, "--precision", label,
              "--batches", *batches, "--iters", args.iters)
        if not args.skip_eval:
            r.run(f"TensorRT {label} mAP", "eval.py", "--model", engine, "--precision", label,
                  *eval_set, "--batch", max_eval_batch)
 
    if args.dry_run:
        return
 
    table = summarize(run_start, stem, batches)
    out = Path("results") / f"summary_{stem}_{run_start.replace(':', '')}.md"
    out.write_text(table)
 
    print("\n" + "=" * 60)
    print(table)
    print("step times: " + ", ".join(f"{n} {s:.0f}s" for n, s in r.steps))
    print(f"summary -> {out}")
 
 
if __name__ == "__main__":
    main()