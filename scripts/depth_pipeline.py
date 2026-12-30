"""
Run the whole Depth Anything V2 pipeline with one command:
PyTorch latency -> ONNX export -> (INT8 quantization) -> engine builds -> latency -> agreement with PyTorch

Writes <results-dir>/bench_depth.csv, fidelity_depth.csv and summary_depth_*.md.
ONNX files and engines go to <models-dir>. For a trial run, point both somewhere else:

    python scripts/depth_pipeline.py --iters 20 --warmup 10 --num-images 16 --num-calib 2 --cooldown 0 \
        --results-dir data/_dev/depth --models-dir data/_dev/depth
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from pipeline import Runner

NAME = "depth_anything_v2_small"

# int8-linear: INT8 only for linear layers of the Transformer blocks (60 MatMuls). Patch embedding,
# residual additions, LayerNorm and the convolutional neck and head stay out of INT8. So does o_proj:
# TensorRT fuses the quantize node in front of it into the attention kernel, which then runs slower
# (batch 8: 11.6 instead of 8.0 ms over the 12 blocks).
LINEAR_ONLY_EXCLUDE = ["/net/neck/.*", "/net/head/.*", ".*/layer.[0-9]+/Add.*", ".*/embeddings/.*", ".*layernorm.*",
                       ".*/attention/o_proj/.*"]


def variant_name(backend, precision):
    return f"{'PyTorch' if backend == 'pytorch' else 'TensorRT'} {precision.upper()}"


def rows_of_run(csv_path, run_id):
    """The CSVs are append-only: keep only the rows this run wrote."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    return df[df["run_id"] == run_id]


def summary_table(lat, fid, batches, title) -> str:
    """Markdown from this run's rows of both CSVs. Speedups are relative to the first latency variant."""
    lat = lat[lat["mode"] == "pure"]
    b_lo, b_hi = min(batches), max(batches)
    base, rows = None, []
    for backend, precision in dict.fromkeys(zip(lat["backend"], lat["precision"])):
        v = lat[(lat["backend"] == backend) & (lat["precision"] == precision)]
        lo, hi = (v[v["batch"] == b].iloc[-1] for b in (b_lo, b_hi))
        base = base or (variant_name(backend, precision), lo["p50_ms"], hi["p50_ms"])
        f = fid[(fid["backend"] == backend) & (fid["precision"] == precision)] if not fid.empty else fid
        if f.empty:
            agree = "– | – | – | –"
        else:
            f = f.iloc[-1]
            agree = (f"{f['absrel_mean']:.5f} / {f['absrel_worst']:.5f} | {f['delta1_mean']:.5f} | "
                     f"{f['nmae_mean']:.5f} | {f['pearson_mean']:.6f}")
            broken = int(f["nonfinite_px"]), int(f["undefined_images"])
            if any(broken):
                agree += f" (**{broken[0]} non-finite px, {broken[1]} undefined images**)"
        rows.append(
            f"| {variant_name(backend, precision)} | {agree} | {lo['p50_ms']:.2f} / {lo['p99_ms']:.2f} | "
            f"{hi['p50_ms']:.2f} | {hi['fps']:,.0f} | {base[1] / lo['p50_ms']:.2f}× | {base[2] / hi['p50_ms']:.2f}× |"
        )

    images = f"{int(fid['images'].iloc[-1])} images" if not fid.empty else "not measured"
    coverage = "" if fid.empty else (
        f" AbsRel and δ1 use {fid['coverage_mean'].iloc[-1]:.1%} of the pixels on average and "
        f"{fid['coverage_worst'].iloc[-1]:.1%} in the least covered image (near-zero reference pixels are "
        "skipped); NMAE and correlation use all of them.")
    return (
        f"## {title}\n\n"
        f"| Variant | AbsRel vs PyTorch FP32, mean / worst image | δ1 vs PyTorch FP32 | NMAE | Correlation "
        f"| Batch {b_lo} p50 / p99 (ms) | Batch {b_hi} p50 (ms) | Batch {b_hi} FPS "
        f"| Speedup b{b_lo} | Speedup b{b_hi} |\n|---|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(rows)
        + f"\n\nAbsRel, δ1, NMAE and correlation measure **agreement with the FP32 PyTorch output** ({images}), "
        f"not depth accuracy: no ground-truth depth is used.{coverage}\n\n"
        f"Speedups are relative to {base[0]}. PyTorch uses SDPA attention: flash attention in FP16, the "
        "memory-efficient kernel in TF32, so the gap between those two rows is not precision alone.\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--precisions", nargs="+", default=["tf32", "fp16", "int8", "int8-linear"],
                   choices=["fp32", "tf32", "fp16", "int8", "int8-linear"],
                   help="TensorRT variants; int8-linear quantizes only the Transformer's linear layers, minus o_proj")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--num-images", type=int, default=0, help="images for the agreement check, 0 = whole eval split")
    p.add_argument("--num-calib", type=int, default=64)
    p.add_argument("--cooldown", type=int, default=30, help="seconds before each benchmark")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--timing-cache", help="default: <models-dir>/timing.cache")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    run_start = datetime.now().isoformat(timespec="seconds")
    run_id = f"{NAME}_{run_start}"
    results, models = Path(args.results_dir), Path(args.models_dir)
    if not args.dry_run:
        results.mkdir(parents=True, exist_ok=True)
        models.mkdir(parents=True, exist_ok=True)
    bench_csv, fidelity_csv = results / "bench_depth.csv", results / "fidelity_depth.csv"
    onnx = models / f"{NAME}.onnx"
    batches = sorted(set(args.batches))
    profile = (batches[0], batches[len(batches) // 2], batches[-1])  # min, opt, max
    timing = ["--batches", *batches, "--warmup", args.warmup, "--iters", args.iters,
              "--run-id", run_id, "--out", bench_csv]
    r = Runner(args.dry_run)

    for prec in ("tf32", "fp16"):
        r.cool(args.cooldown)
        r.run(f"PyTorch {prec} latency", "depth_bench.py", "--precision", prec, *timing)

    r.run("ONNX export", "depth_export.py", "--out", onnx)

    engines = []
    for prec in args.precisions:
        src = onnx
        if prec.startswith("int8"):
            src = models / f"{NAME}_{prec}.onnx"
            exclude = ["--exclude", *LINEAR_ONLY_EXCLUDE] if prec == "int8-linear" else []
            r.run(f"{prec} quantization", "depth_quantize.py", "--onnx", onnx, "--out", src,
                  "--num-calib", args.num_calib, *exclude)
        engine = models / f"{NAME}_{prec}.engine"
        r.run(f"build {prec}", "build_engine.py", "--onnx", src, "--precision", prec.split("-")[0], "--imgsz", 518,
              "--batch", *profile, "--timing-cache", args.timing_cache or models / "timing.cache", "--out", engine)
        r.cool(args.cooldown)
        r.run(f"TensorRT {prec} latency", "depth_bench.py", "--precision", prec, "--engine", engine, *timing)
        engines.append(f"{prec}={engine}")

    r.run("agreement with PyTorch FP32", "depth_fidelity.py", "--pytorch", "tf32", "fp16", "--engines", *engines,
          "--num-images", args.num_images, "--batch", min(4, profile[2]), "--run-id", run_id, "--out", fidelity_csv)
    if args.dry_run:
        return

    lat, fid = rows_of_run(bench_csv, run_id), rows_of_run(fidelity_csv, run_id)
    if lat.empty:
        sys.exit("no benchmark rows found for this run")
    table = summary_table(lat, fid, batches, f"{NAME} — {run_start}")
    out = results / f"summary_depth_{run_start.replace(':', '')}.md"
    out.write_text(table)
    print("\n" + "=" * 60)
    print(table)
    print("step times: " + ", ".join(f"{n} {s:.0f}s" for n, s in r.steps))
    print(f"summary -> {out}")


if __name__ == "__main__":
    main()
