"""
INT8 post-training quantization of the Depth Anything V2 ONNX model with ModelOpt (Q/DQ nodes).
Same method as quantize_int8.py, but the calibration images get the depth model's own preprocessing.

Usage (inside the container, from /workspace/proj):
    python scripts/depth_quantize.py
    python scripts/depth_quantize.py --exclude "/net/neck/.*" "/net/head/.*"   # INT8 backbone only
"""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from depth_common import ImageList, read_list
from quantize_int8 import check_excludes, check_quantized, isolated, patch_calibration_provider, qdq_stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", default="models/depth_anything_v2_small.onnx")
    p.add_argument("--calib-list", default="data/coco/splits/calib.txt")
    p.add_argument("--num-calib", type=int, default=64)
    p.add_argument("--method", choices=["entropy", "max"], default="max",
                   help="max keeps the full value range; entropy clips rare outliers")
    p.add_argument("--exclude", nargs="*", default=[], help="node names (regex) to keep in higher precision")
    p.add_argument("--high-precision", choices=["fp16", "fp32"], default="fp32",
                   help="type of the unquantized layers in the file; fp32 leaves FP16 selection to TensorRT")
    p.add_argument("--out", help="default: <stem>_int8.onnx")
    args = p.parse_args()

    from modelopt.onnx.quantization import quantize

    onnx_path = Path(args.onnx)
    out = Path(args.out) if args.out else onnx_path.with_name(f"{onnx_path.stem}_int8.onnx")
    excluded = check_excludes(onnx_path, args.exclude) if args.exclude else {}

    images = ImageList(read_list(args.calib_list, args.num_calib))
    calib = np.stack([images[i].numpy() for i in range(len(images))])
    print(f"calibration data {calib.shape}, method {args.method}")

    served = patch_calibration_provider()  # without it ModelOpt 0.41 calibrates on the last image only
    t0 = time.perf_counter()
    with isolated(onnx_path, out) as (src, tmp_out):  # ModelOpt would rewrite the source file in place
        quantize(
            onnx_path=str(src),
            quantize_mode="int8",
            calibration_data=calib,
            calibration_method=args.method,
            calibration_eps=["cpu"],  # the container has the CPU build of ONNX Runtime
            nodes_to_exclude=args.exclude or None,
            high_precision_dtype=args.high_precision,
            output_path=str(tmp_out),
        )
        secs = time.perf_counter() - t0
        assert len(served) == len(calib), f"calibration used {len(served)} of {len(calib)} images"
        quantized = check_quantized(tmp_out, args.exclude)

    stats = qdq_stats(out)
    meta = {
        "source": str(onnx_path),
        "onnx": str(out),
        "method": args.method,
        "num_calib": len(calib),
        "calib_images_served": len(served),
        "calib_list": args.calib_list,
        "excluded": excluded,
        "high_precision": args.high_precision,
        "quantize_seconds": round(secs, 1),
        "peak_ram_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
        "quantized_layers": quantized,  # op type -> count
        **stats,
    }
    # not <stem>.json: build_engine.py writes the engine record there and would overwrite this one
    out.with_suffix(".quant.json").write_text(json.dumps(meta, indent=2))
    print(f"done in {secs:.0f}s  peak RAM {meta['peak_ram_gb']} GB  "
          f"Q/DQ {stats['quantize_nodes']}/{stats['dequantize_nodes']}  -> {out}")


if __name__ == "__main__":
    main()
