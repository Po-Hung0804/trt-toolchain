"""
Summarize Nsight Systems traces made by profile_nsight.py (SQLite export).

GPU work is assigned to a frame and stage by the API call that launched it (correlation ID), because kernels usually
start after the NVTX range that launched them has ended. All numbers are medians over frames:
  kernels      kernels executed; launch calls: API calls that started them (a CUDA graph starts all of its kernels at once)
  GPU span     first GPU activity to last GPU activity of the frame
  GPU busy     part of the span in which at least one kernel or copy runs (overlapping streams count once)
  GPU idle     rest of the span, split by the state of the next GPU activity when the gap began:
                 late launch   the CPU had not launched it yet
                 queued        already launched, but not started (submission delay or waiting for a dependency)

Usage:
  python3 scripts/parse_nsight.py data/nsight/pytorch_b1.sqlite data/nsight/trt_b1.sqlite data/nsight/trt-graph_b1.sqlite
"""
import argparse
import csv
import sqlite3
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import median

STAGES = ["upload", "preprocess_gpu", "inference", "download", "sync"]
PID_MASK = ~0xFFFFFF  # globalTid = process part + 24-bit thread ID


def load_ranges(db):
    # push/pop ranges of the default NVTX domain; TensorRT and PyTorch libraries use domains of their own
    names = ",".join(f"'{n}'" for n in ["frame", *STAGES])
    return db.execute(
        "SELECT n.start, n.end, COALESCE(n.text, s.value) AS name, n.globalTid FROM NVTX_EVENTS n "
        "LEFT JOIN StringIds s ON s.id = n.textId "
        f"WHERE n.domainId = 0 AND n.end IS NOT NULL AND name IN ({names}) ORDER BY n.start").fetchall()


def load_activities(db):
    # (start, end, kind, name, process, correlation ID); tables without events are missing from the export
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    out = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        out += db.execute("SELECT k.start, k.end, 'kernel', s.value, k.globalPid, k.correlationId "
                          "FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON s.id = k.shortName").fetchall()
    for kind in ("memcpy", "memset", "graph_trace"):
        table = f"CUPTI_ACTIVITY_KIND_{kind.upper()}"
        if table in tables:
            out += db.execute(f"SELECT start, end, '{kind}', '{kind}', globalPid, correlationId FROM {table}").fetchall()
    return out


def merge(intervals):
    # union of (start, end) intervals
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def busy(intervals):
    return sum(end - start for start, end in merge(intervals))


def find_gaps(acts):
    """Gaps between activities of one frame, as (length, late launch?, previous activity, next activity)."""
    gaps = []
    acts = sorted(acts, key=lambda a: a["start"])
    last = acts[0]
    for a in acts[1:]:
        if a["start"] > last["end"]:
            gaps.append((a["start"] - last["end"], a["launched"] > last["end"], last, a))
        if a["end"] > last["end"]:
            last = a
    return gaps


def summarize(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ranges = load_ranges(db)
    frames = [r for r in ranges if r[2] == "frame"]
    if not frames:
        raise SystemExit(f"{path}: no 'frame' NVTX ranges found (was the trace made by profile_nsight.py?)")
    starts = [f[0] for f in frames]
    launches = {(tid & PID_MASK, corr): (start, tid) for start, tid, corr in
                db.execute("SELECT start, globalTid, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME")}

    def frame_of(time, tid):
        i = bisect_right(starts, time) - 1
        return i if i >= 0 and time <= frames[i][1] and tid == frames[i][3] else None

    stage_ranges = defaultdict(list)
    for start, end, name, tid in ranges:
        if name != "frame" and (i := frame_of(start, tid)) is not None:
            stage_ranges[i].append((start, end, name))

    acts, unmatched = defaultdict(list), 0
    for start, end, kind, name, pid, corr in load_activities(db):
        launched, tid = launches.get((pid, corr), (None, None))
        if launched is None:
            unmatched += 1  # its API call is missing from the trace, so its frame is unknown
            continue
        if (i := frame_of(launched, tid)) is None:
            continue  # warm-up, model loading, ...
        stage = next((n for s, e, n in stage_ranges[i] if s <= launched <= e), "other")
        acts[i].append({"start": start, "end": end, "kind": kind, "name": name, "corr": corr,
                        "launched": launched, "stage": stage})
    db.close()
    if len(acts) < len(frames):
        raise SystemExit(f"{path}: {len(frames) - len(acts)} of {len(frames)} frames have no GPU activity in the trace")

    per_frame, gaps = [], []
    for i, frame in enumerate(frames):
        a = acts[i]
        span = max(x["end"] for x in a) - min(x["start"] for x in a)
        g = find_gaps(a)
        gaps += g
        work = [x for x in a if x["kind"] in ("kernel", "graph_trace")]
        infer = [x for x in work if x["stage"] == "inference"]
        row = {
            "kernels": sum(x["kind"] == "kernel" for x in work),
            "infer_kernels": sum(x["kind"] == "kernel" for x in infer),
            "infer_launch_calls": len({x["corr"] for x in infer}),
            "frame_ms": (frame[1] - frame[0]) / 1e6,
            "span_ms": span / 1e6,
            "busy_ms": busy((x["start"], x["end"]) for x in a) / 1e6,
            "idle_late_launch_ms": sum(x[0] for x in g if x[1]) / 1e6,
            "idle_queued_ms": sum(x[0] for x in g if not x[1]) / 1e6,
        }
        for stage in STAGES:
            mine = [(x["start"], x["end"]) for x in a if x["stage"] == stage]
            row[f"{stage}_cpu_ms"] = sum(e - s for s, e, n in stage_ranges[i] if n == stage) / 1e6
            row[f"{stage}_busy_ms"] = busy(mine) / 1e6
            row[f"{stage}_span_ms"] = (max(e for _, e in mine) - min(s for s, _ in mine)) / 1e6 if mine else 0.0
        per_frame.append(row)

    stats = {k: round(median(r[k] for r in per_frame), 3) for k in per_frame[0]}
    graph_blocks = any(x["kind"] == "graph_trace" for a in acts.values() for x in a)
    return {"trace": Path(path).stem, "frames": len(frames), **stats, "graph_blocks": graph_blocks,
            "unmatched": unmatched,
            "gaps": sorted(gaps, key=lambda g: g[0], reverse=True)}


def report(summaries, top=5):
    def line(label, cells):
        print(f"{label:<34}" + "".join(f"{c:>18}" for c in cells))

    for s in summaries:
        if s["unmatched"]:
            print(f"WARNING: {s['trace']}: {s['unmatched']} GPU activities have no matching API call and are not "
                  "counted; kernel counts and busy time may be too low")
    line("median per frame", [s["trace"][-17:] for s in summaries])
    line("frames", [s["frames"] for s in summaries])
    for key, label in [("kernels", "kernels, whole frame"), ("infer_kernels", "kernels, inference"),
                       ("infer_launch_calls", "launch calls, inference")]:
        # With --graph-trace graph the kernels inside a replay are not recorded individually
        line(label, ["not recorded" if s["graph_blocks"] and key != "infer_launch_calls" else f"{s[key]:g}"
                     for s in summaries])
    for key, label in [("frame_ms", "frame, wall clock"), ("span_ms", "GPU span"), ("busy_ms", "GPU busy"),
                       ("idle_late_launch_ms", "GPU idle, late launch"), ("idle_queued_ms", "GPU idle, queued")]:
        line(label, [f"{s[key]:.3f} ms" for s in summaries])
    line("GPU busy / span", [f"{100 * s['busy_ms'] / s['span_ms']:.0f}%" for s in summaries])

    print("\nstage: CPU time in the range | GPU span | GPU busy (ms)")
    for stage in STAGES:
        line(f"  {stage}", [f"{s[f'{stage}_cpu_ms']:.2f}|{s[f'{stage}_span_ms']:.2f}|{s[f'{stage}_busy_ms']:.2f}"
                            for s in summaries])

    for s in summaries:
        print(f"\nlargest GPU gaps in {s['trace']} (all frames):")
        for ns, late, before, after in s["gaps"][:top]:
            print(f"  {ns / 1e6:7.3f} ms  {'late launch' if late else 'queued':<12}"
                  f"{before['stage']}:{before['name'][:40]} -> {after['stage']}:{after['name'][:40]}")


def write_csv(summaries, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        for s in summaries:
            row = {k: v for k, v in s.items() if k != "gaps"}
            row["largest_gap_ms"] = round(s["gaps"][0][0] / 1e6, 3) if s["gaps"] else 0.0
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
                new_file = False
            writer.writerow(row)
    print(f"\nAppended {len(summaries)} rows to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="SQLite files from `nsys export --type=sqlite`")
    p.add_argument("--top", type=int, default=5, help="largest gaps to list for each trace")
    p.add_argument("--out", help="also append the summary to this CSV")
    args = p.parse_args()

    summaries = [summarize(f) for f in args.files]
    report(summaries, args.top)
    if args.out:
        write_csv(summaries, args.out)


if __name__ == "__main__":
    main()
