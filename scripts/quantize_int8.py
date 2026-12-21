"""
INT8 post-training quantization (PTQ) of an ONNX model with NVIDIA ModelOpt.

Instead of TensorRT's older implicit calibration, ModelOpt inserts explicit
QuantizeLinear / DequantizeLinear (Q/DQ) pairs into ONNX graph. 
Each pair carries the scale chosen from calibration images, and TensorRT then builds INT8
kernels exactly where the Q/DQ nodes are. Layers can be kept in highter precision
by excluding them, which is how mixed precision is done later

Usage (inside the container, from /workspace/proj):
  python scripts/quantize_int8.py --onnx models/yolo11n.onnx
  python scripts/quantize_int8.py --onnx models/yolo11n.onnx --method max --num-calib 500
  python scripts/quantize_int8.py --onnx models/yolo11n.onnx --exclude "/model.23/.*"   # keep the head in FP16
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np 


def letterbox(img, size):
    # resize keeping aspect ratio, pad to size x size with gray
    import cv2

    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top : top + nh, left : left + nw] = resized
    return out

def load_calibration(list_path, n, size):
    import cv2

    paths=[p for p in list_path.read_text().split() if p][:n]
    assert paths, f"no images listed in {list_path} (run split_coco.py first)"
    batch = np.empty((len(paths), 3, size, size), dtype=np.float32)
    for i, path in enumerate(paths):
        img = cv2.imread(path)
        assert img is not None, f"cannot read {path}"
        img = letterbox(img, size)[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
        batch[i] = img / 255.0
    return batch

def check_excludes(onnx_path: Path, patterns):
    """ModelOpt matches exclude patterns with re.match, i.e. from the start of the node name.
    A pattern that matches nothing is silently ignored there, so fail loudly here instead."""
    import re
 
    import onnx
 
    names = [n.name for n in onnx.load(str(onnx_path)).graph.node]
    counts = {pat: sum(1 for n in names if re.match(pat, n)) for pat in patterns}
    missing = [pat for pat, c in counts.items() if c == 0]
    if missing:
        sample = "\n  ".join(names[:3] + ["..."] + names[-3:])
        raise SystemExit(
            f"exclude pattern(s) {missing} match no node (matching starts at the beginning of the name).\n"
            f"node names look like:\n  {sample}"
        )
    return counts


def qdq_stats(path):
    import onnx
 
    ops = Counter(n.op_type for n in onnx.load(str(path)).graph.node)
    return {"quantize_nodes": ops.get("QuantizeLinear", 0), "dequantize_nodes": ops.get("DequantizeLinear", 0),
            "total_nodes": sum(ops.values())}

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", required=True)
    p.add_argument("--calib-list", default="data/coco/splits/calib.txt")
    p.add_argument("--num-calib", type=int, default=256,
                   help="calibration images; 256 x 640x640 float32 is about 1.2 GB of RAM")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--method", choices=["entropy", "max"], default="entropy",
                   help="entropy clips rare outliers to keep resolution for common values; max keeps the full range")
    p.add_argument("--exclude", nargs="*", default=[], help="node names (regex) to keep in higher precision")
    p.add_argument("--high-precision", choices=["fp16", "fp32"], default="fp16",
                   help="type ModelOpt stores unquantized layers in; fp32 adds no Cast nodes and leaves "
                        "FP16 selection to TensorRT")
    p.add_argument("--out", help="default: models/<stem>_int8.onnx")
    args = p.parse_args()
 
    from modelopt.onnx.quantization import quantize
 
    onnx_path = Path(args.onnx)
    out = Path(args.out) if args.out else onnx_path.with_name(f"{onnx_path.stem}_int8.onnx")
 
    excluded_nodes = check_excludes(onnx_path, args.exclude) if args.exclude else {}
    for pat, count in excluded_nodes.items():
        print(f"exclude {pat!r}: {count} nodes stay out of INT8")
 
    t0 = time.perf_counter()
    calib = load_calibration(Path(args.calib_list), args.num_calib, args.imgsz)
    print(f"calibration data {calib.shape}, {calib.nbytes / 2**30:.2f} GB, loaded in {time.perf_counter() - t0:.0f}s")
 
    kwargs = dict(
        onnx_path=str(onnx_path),
        quantize_mode="int8",
        calibration_data=calib,
        calibration_method=args.method,
        nodes_to_exclude=args.exclude or None,
        high_precision_dtype=args.high_precision,
        output_path=str(out),
    )
    t0 = time.perf_counter()
    try:
        # The container has the CPU build of ONNX Runtime, so calibrate on CPU.
        quantize(**kwargs, calibration_eps=["cpu"])
    except TypeError:
        quantize(**kwargs)  # older ModelOpt without calibration_eps
    secs = time.perf_counter() - t0
 
    stats = qdq_stats(out)
    meta = {
        "source": str(onnx_path),
        "onnx": str(out),
        "method": args.method,
        "num_calib": len(calib),
        "calib_list": args.calib_list,
        "excluded": excluded_nodes,  # pattern -> number of matching nodes
        # fp16: ModelOpt converts unquantized layers to FP16 and inserts Cast nodes (graph I/O stays FP32)
        "high_precision": args.high_precision,
        "quantize_seconds": round(secs, 1),
        **stats,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"done in {secs:.0f}s  Q/DQ pairs {stats['quantize_nodes']}/{stats['dequantize_nodes']}  -> {out}")
 
 
if __name__ == "__main__":
    main()
 