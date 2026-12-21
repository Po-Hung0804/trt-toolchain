"""
Summarize what TensorRT built: layer counts, reformat layers, and precison per layer.

Usage
1. compare two engine
    python scripts/inspect_engine.py models/yolo11n_fp16.layers.json models/yolo11n_int8.layers.json
2. check one engine 
    python scripts/inspect_engine.py models/yolo11n_int8.layers.json --list reformat
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def layers_of(path):
    data=json.loads(path.read_text())
    layers=data.get("Layers", data) if isinstance(data, dict) else data
    if layers and isinstance(layers[0], str):
        raise SystemExit(f"{path}: layer info has names only; rebuild with build_engine.py (DETAILED verbosity)")
    return layers


def out_dtype(layer: dict):
    # precision of layer's first output
    outs=layer.get("Outputs") or []
    fmt=(outs[0].get("Format/Datatype", "") if outs else "").lower()
    for key, name in (("int8", "INT8"), ("half", "FP16"), ("fp8", "FP8"), ("float", "FP32"), ("int32", "INT32"), ("bool", "BOOL")):
        if key in fmt:
            return name
    return "other"


def is_reformat(layer):
    name=layer.get("Name", "")
    return layer.get("LayerType", "")=="Reformat" or "Reformatting CopyNode" in name or "reformat" in name.lower()


def summarize(path):
    layers = layers_of(path)
    reformats = [l for l in layers if is_reformat(l)]
    compute = [l for l in layers if not is_reformat(l)]
    return {
        "engine": path.name.replace(".layers.json", ""),
        "layers": len(layers),
        "reformat": len(reformats),
        "types": Counter(l.get("LayerType", "?") for l in compute),
        "precision": Counter(out_dtype(l) for l in compute),
        "_layers": layers,
    }

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="<engine>.layers.json files from build_engine.py")
    p.add_argument("--list", choices=["reformat", "all"], help="print the layer names of the last file")
    p.add_argument("--grep", help="with --list: only names matching this regex")
    args = p.parse_args()
 
    stats = [summarize(Path(f)) for f in args.files]
 
    width = max(len(s["engine"]) for s in stats)
    print(f"{'engine':<{width}}  {'layers':>6}  {'reformat':>8}  precision of compute layers")
    for s in stats:
        prec = ", ".join(f"{k} {v}" for k, v in s["precision"].most_common())
        print(f"{s['engine']:<{width}}  {s['layers']:>6}  {s['reformat']:>8}  {prec}")
 
    print("\nlayer types (compute layers only):")
    kinds = sorted({k for s in stats for k in s["types"]}, key=lambda k: -max(s["types"][k] for s in stats))
    print(f"  {'type':<22}" + "".join(f"{s['engine'][-12:]:>14}" for s in stats))
    for k in kinds:
        print(f"  {k:<22}" + "".join(f"{s['types'][k]:>14}" for s in stats))
 
    if args.list:
        s = stats[-1]
        print(f"\n{args.list} layers in {s['engine']}:")
        for l in s["_layers"]:
            if args.list == "reformat" and not is_reformat(l):
                continue
            name = l.get("Name", "?")
            if args.grep and not re.search(args.grep, name):
                continue
            print(f"  [{out_dtype(l):>5}] {l.get('LayerType', '?'):<12} {name[:150]}")
 
 
if __name__ == "__main__":
    main()