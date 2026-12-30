"""
Export Depth Anything V2 Small to ONNX: export, slim, check, then compare PyTorch with ONNX Runtime.
Same steps as export_onnx.py; the input contract (normalization inside the graph) is in depth_common.py.

Usage (inside the container, from /workspace/proj):
    python scripts/depth_export.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from depth_common import IMGSZ, MODEL_DIR, ImageList, agreement, load_model, read_list, set_tf32
from export_onnx import op_histogram, slim


def export(model, path, opset):
    def fixed_grid(self, embeddings, height, width):
        # The input size is fixed at the training grid, so the stored position embeddings are used as
        # they are. The library would trace a pointless bicubic 37x37 -> 37x37 resize into the graph.
        return self.position_embeddings

    emb = model.net.backbone.embeddings
    assert emb.position_embeddings.shape[1] == (IMGSZ // emb.patch_size) ** 2 + 1
    emb.interpolate_pos_encoding = fixed_grid.__get__(emb)
    try:
        torch.onnx.export(
            model,
            torch.zeros(1, 3, IMGSZ, IMGSZ, device="cuda"),
            str(path),
            dynamo=False,
            opset_version=opset,
            input_names=["images"],
            output_names=["depth"],
            dynamic_axes={"images": {0: "batch"}, "depth": {0: "batch"}},
            do_constant_folding=True,
        )
    finally:
        del emb.interpolate_pos_encoding  # verify against the unpatched model


def verify(model, path, images, batch, tol):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    data = ImageList(read_list(images, batch))
    real = np.stack([data[i].numpy() for i in range(len(data))])
    noise = np.random.default_rng(0).random((batch, 3, IMGSZ, IMGSZ), dtype=np.float32)
    inputs = {"real, batch 1": real[:1], f"real, batch {len(real)}": real, f"random, batch {batch}": noise}

    results = []
    for name, x in inputs.items():
        with torch.inference_mode():
            ref = model(torch.from_numpy(x).cuda()).cpu()
        out = torch.from_numpy(sess.run(["depth"], {"images": x})[0])
        assert ref.shape == out.shape, f"{name}: shape mismatch {ref.shape} vs {out.shape}"
        # The output has no unit, so judge the largest pixel error against each image's own peak
        rel = float(((ref - out).abs().amax((1, 2)) / ref.amax((1, 2))).max())
        m = agreement(ref, out)
        results.append(
            {
                "input": name,
                "shape": list(out.shape),
                "max_abs_diff": round(float((ref - out).abs().max()), 6),
                "max_diff_vs_peak": round(rel, 8),
                "absrel": round(float(m["absrel"].max()), 8),
                "pass": rel < tol,  # False for nan
            }
        )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL_DIR)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--images", default="data/coco/splits/eval.txt", help="real images for the numerical check")
    p.add_argument("--verify-batch", type=int, default=4)
    p.add_argument("--tol", type=float, default=1e-3, help="max pixel difference, as a fraction of the image's peak")
    p.add_argument("--out", default="models/depth_anything_v2_small.onnx")
    args = p.parse_args()

    import onnx

    assert torch.cuda.is_available(), "CUDA not available: did you run the container with --gpus all?"
    set_tf32(False)  # true FP32 reference, so the check tests the export and not TF32 rounding

    net = load_model(args.model).cuda()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] export  -> {path}  (opset {args.opset})")
    export(net, path, args.opset)
    ops_before = op_histogram(path)
    slim(path)
    ops_after = op_histogram(path)
    print(f"[2/4] slim    nodes {sum(ops_before.values())} -> {sum(ops_after.values())}")
    onnx.checker.check_model(str(path))
    print("[3/4] check   onnx.checker OK")

    print("[4/4] verify  PyTorch (GPU, FP32) vs ONNX Runtime (CPU)")
    results = verify(net, path, args.images, args.verify_batch, args.tol)
    for r in results:
        print(f"      {'PASS' if r['pass'] else 'FAIL'}  {r['input']:<18} max diff {r['max_abs_diff']:.2e} "
              f"({r['max_diff_vs_peak']:.2e} of peak)  AbsRel {r['absrel']:.2e}")

    meta = {
        "source": args.model,
        "onnx": str(path),
        "size_mb": round(path.stat().st_size / 2**20, 2),
        "opset": args.opset,
        "input": {"name": "images", "shape": ["batch", 3, IMGSZ, IMGSZ], "range": "RGB float32 in [0, 1]",
                  "normalization": "ImageNet mean/std, inside the graph"},
        "output": {"name": "depth", "layout": "(batch, height, width) relative inverse depth"},
        "torch": torch.__version__,
        "onnx_version": onnx.__version__,
        "nodes_before_slim": sum(ops_before.values()),
        "nodes_after_slim": sum(ops_after.values()),
        "op_types": dict(ops_after.most_common()),
        "tol": args.tol,
        "verify": results,
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"\nTop ops: {', '.join(f'{k}×{v}' for k, v in ops_after.most_common(8))}")
    print(f"Size {meta['size_mb']} MB, metadata -> {path.with_suffix('.json')}")

    if not all(r["pass"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
