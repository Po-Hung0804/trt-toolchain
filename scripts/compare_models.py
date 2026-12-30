"""
Compare FP16, INT8 and mixed INT8 across model sizes, from the CSVs the benchmarks append to.
Question to answer: does INT8 beat FP16 once the model is large enough?

Everything in one table row comes from one pipeline.py run (same run_id): the variant, the FP16 it is
compared with, and the mAP. For each variant the newest run is used that has
  - the engine named exactly <model>_<variant>, backend tensorrt, mode "pure"
  - every requested batch, for the variant and for FP16, with at least --min-iters iterations
  - for INT8: calibration on at least --min-calib distinct images
Rejected runs are listed with the reason. Rows written before run ids existed are always rejected; that
includes the INT8 engines that ModelOpt calibrated on a single image. mAP must be measured on exactly
--images images, not on a random subset.

Usage:
    python scripts/compare_models.py
    python scripts/compare_models.py --models yolo11n yolo11s --out results/comparison.md
"""

import argparse
from pathlib import Path

import pandas as pd

VARIANTS = {"fp16": "FP16", "int8": "INT8", "int8-mixed": "INT8 mixed"}


def latency_of(run_rows, model, variant, batches, min_iters, min_calib):
    """(run, None) or (None, reason it cannot be used) for one variant within one pipeline run."""
    rows = run_rows[(run_rows["model"] == f"{model}_{variant}") & (run_rows["precision"] == variant)]
    p50 = dict(zip(rows["batch"], rows["p50_ms"]))
    name = VARIANTS[variant]
    if not set(batches) <= set(p50):
        return None, f"{name} is missing a batch or was not measured"
    rows = rows[rows["batch"].isin(batches)]
    if not (rows["iters"] >= min_iters).all():  # also false for blank values
        return None, f"{name} has fewer than {min_iters} iterations"
    if variant != "fp16" and not (rows["calib_images"] >= min_calib).all():
        return None, f"{name} calibration on {min_calib}+ images is not recorded"
    last = rows.iloc[-1]
    return {"timestamp": last["timestamp"], "p50": p50, "env": (last["gpu"], last["tensorrt"])}, None


def pick_map(acc, model, variant, run_id, images):
    rows = acc[(acc["run_id"] == run_id) & (acc["model"] == f"{model}_{variant}") & (acc["precision"] == variant)
               & (acc["backend"] == "tensorrt") & (acc["images"] == images) & acc["seed"].isna()]
    return None if rows.empty else float(rows.iloc[-1]["map50_95"])


def collect(lat, acc, models, batches, images, min_iters=1000, min_calib=256):
    lat = lat.reindex(columns=lat.columns.union(["run_id", "iters", "calib_images"]))
    acc = acc.reindex(columns=acc.columns.union(["run_id"]))
    lat = lat[(lat["backend"] == "tensorrt") & (lat["mode"] == "pure")]
    rows = []
    for model in models:
        for variant in VARIANTS:
            row = {"model": model, "variant": variant, "run_id": None, "run": None, "ref": None,
                   "map": None, "speedup": {}, "rejected": []}
            rows.append(row)
            mine = lat[(lat["model"] == f"{model}_{variant}") & (lat["precision"] == variant)]
            n_old = mine[mine["run_id"].isna()]["timestamp"].nunique()
            if n_old:
                row["rejected"].append(f"{n_old} older benchmark(s) without a run id")
            newest_first = mine.dropna(subset=["run_id"]).groupby("run_id")["timestamp"].max()
            for run_id in newest_first.sort_values(ascending=False).index:
                in_run = lat[lat["run_id"] == run_id]
                run, why = latency_of(in_run, model, variant, batches, min_iters, min_calib)
                ref = None
                if run and variant != "fp16":
                    ref, why = latency_of(in_run, model, "fp16", batches, min_iters, min_calib)
                if why:
                    row["rejected"].append(f"{run_id}: {why}")
                    continue
                row.update(run_id=run_id, run=run, ref=ref, map=pick_map(acc, model, variant, run_id, images))
                if ref:
                    row["speedup"] = {b: ref["p50"][b] / run["p50"][b] for b in batches}
                break
    return rows


def verdict(speedup, margin):
    if speedup > 1 + margin:
        return "faster than FP16"
    if speedup < 1 - margin:
        return "slower than FP16"
    return "same as FP16 within noise"


def render(rows, batches, images, margin):
    head = ["Model", "Variant", f"mAP50-95 ({images} images)"]
    for b in batches:
        head += [f"Batch {b} p50 (ms)", f"FP16 ref b{b} (ms)", f"Speedup vs FP16 b{b}"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["model"], VARIANTS[r["variant"]], f"{r['map']:.4f}" if r["map"] is not None else "–"]
        for b in batches:
            cells += [f"{r['run']['p50'][b]:.2f}" if r["run"] else "–",
                      f"{r['ref']['p50'][b]:.2f}" if r["ref"] else "–",
                      f"{r['speedup'][b]:.2f}×" if r["speedup"] else "–"]
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", f"INT8 against FP16 (differences under {margin:.0%} count as noise):", ""]
    for r in rows:
        if r["variant"] == "fp16":
            continue
        name = f"{r['model']} {VARIANTS[r['variant']]}"
        if r["speedup"]:
            lines.append(f"- {name}: " + ", ".join(
                f"batch {b} {verdict(s, margin)} ({s:.2f}×)" for b, s in r["speedup"].items()))
        else:
            lines.append(f"- {name}: no data")

    lines += ["", "Runs used:", ""]
    for r in rows:
        name = f"{r['model']} {VARIANTS[r['variant']]}"
        if r["run"]:
            lines.append(f"- {name}: {r['run_id']}" + ("" if r["map"] is not None else " (no matching mAP)"))
        else:
            lines.append(f"- {name}: none")
        lines += [f"  - rejected: {why}" for why in r["rejected"]]
    envs = {x["env"] for r in rows for x in (r["run"], r["ref"]) if x}
    if len(envs) > 1:
        lines += ["", f"Warning: rows come from different GPUs or TensorRT versions: {sorted(envs)}"]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s", "yolo11m"])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    p.add_argument("--images", type=int, default=4500, help="only use mAP rows measured on this many images")
    p.add_argument("--min-iters", type=int, default=1000, help="reject shorter benchmarks")
    p.add_argument("--min-calib", type=int, default=256, help="reject INT8 calibrated on fewer images")
    p.add_argument("--margin", type=float, default=0.05,
                   help="YOLO11n FP16 batch-8 p50 varied by about 5%% between runs")
    p.add_argument("--latency", default="results/bench_tensorrt.csv")
    p.add_argument("--accuracy", default="results/baseline_accuracy.csv")
    p.add_argument("--out", help="also write the table to this file")
    args = p.parse_args()

    rows = collect(pd.read_csv(args.latency), pd.read_csv(args.accuracy), args.models, args.batches, args.images,
                   args.min_iters, args.min_calib)
    table = render(rows, args.batches, args.images, args.margin)
    print(table)
    if args.out:
        Path(args.out).write_text(table)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
