"""
How closely does each variant reproduce the FP32 PyTorch depth map, on real images?

This is AGREEMENT WITH PYTORCH, NOT DEPTH ACCURACY: there is no ground-truth depth here, so a perfect
score only says that optimizing the model did not change its predictions.
Reference: strict FP32 PyTorch (TF32 off). Metric definitions are in depth_common.agreement().

Usage (inside the container, from /workspace/proj):
    python scripts/depth_fidelity.py --pytorch tf32 fp16 \
        --engines tf32=models/depth_anything_v2_small_tf32.engine fp16=models/depth_anything_v2_small_fp16.engine
"""

import argparse
from datetime import datetime
from pathlib import Path

import torch

from bench import append_csv
from depth_bench import torch_variant
from depth_common import MODEL_DIR, ImageList, aggregate, agreement, read_list, set_tf32


def engine_variant(path):
    from bench_trt import TRT_TO_TORCH, execute, io_names, load_engine, set_shape

    engine = load_engine(Path(path))
    in_name, out_name = io_names(engine)
    in_dtype = TRT_TO_TORCH[engine.get_tensor_dtype(in_name)]
    out_dtype = TRT_TO_TORCH[engine.get_tensor_dtype(out_name)]
    ctx = engine.create_execution_context()
    stream = torch.cuda.Stream()  # as in bench_trt.py, enqueueV3 should not run on the default stream

    def infer(x):
        x = x.to(in_dtype).contiguous()
        set_shape(ctx, in_name, tuple(x.shape))
        out = torch.empty(tuple(ctx.get_tensor_shape(out_name)), device="cuda", dtype=out_dtype)
        ctx.set_tensor_address(in_name, x.data_ptr())
        ctx.set_tensor_address(out_name, out.data_ptr())
        torch.cuda.synchronize()  # x is written on the default stream
        execute(ctx, stream.cuda_stream)
        stream.synchronize()  # x must stay alive until the engine has read it
        return out.float()

    infer.engine = engine  # the context does not keep its engine alive
    return infer


def compare(reference, variants, x):
    """Agreement of every variant with the reference on one batch. TF32 is a process-wide switch, so it
    is set before each call: off for the reference, on only for the PyTorch TF32 variant."""
    set_tf32(False)
    ref = reference(x)
    result = {}
    for key, fn in variants.items():
        set_tf32(key == ("pytorch", "tf32"))
        result[key] = {k: v.cpu() for k, v in agreement(ref, fn(x)).items()}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL_DIR)
    p.add_argument("--pytorch", nargs="*", default=[], choices=["tf32", "fp16"])
    p.add_argument("--engines", nargs="*", default=[], metavar="LABEL=PATH")
    p.add_argument("--images", default="data/coco/splits/eval.txt")
    p.add_argument("--num-images", type=int, default=0, help="0 = all; otherwise spread evenly over the list")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--run-id", default="", help="set by depth_pipeline.py; ties the rows of one run together")
    p.add_argument("--out", default="results/fidelity_depth.csv")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA not available: did you run the container with --gpus all?"
    paths = read_list(args.images, args.num_images)
    loader = torch.utils.data.DataLoader(ImageList(paths), args.batch, num_workers=args.workers, pin_memory=True)

    reference = torch_variant(args.model, "fp32")
    variants = {("pytorch", prec): torch_variant(args.model, prec) for prec in args.pytorch}
    for spec in args.engines:
        label, _, path = spec.partition("=")
        assert path, f"--engines takes LABEL=PATH, got {spec!r}"
        variants["tensorrt", label] = engine_variant(path)
    assert variants, "nothing to compare: pass --pytorch and/or --engines"

    # Every variant sees the same tensor in the same pass, so inputs cannot differ between them
    collected = {key: [] for key in variants}
    with torch.inference_mode():
        for i, x in enumerate(loader):
            for key, part in compare(reference, variants, x.cuda(non_blocking=True)).items():
                collected[key].append(part)
            if (i + 1) % 100 == 0:
                print(f"  {min((i + 1) * args.batch, len(paths))}/{len(paths)} images", flush=True)

    timestamp = datetime.now().isoformat(timespec="seconds")
    print(f"\nAgreement with FP32 PyTorch on {len(paths)} images (not depth accuracy)")
    print(f"{'variant':<22} {'AbsRel':>9} {'worst':>9} {'delta1':>8} {'NMAE':>9} {'corr':>9} {'non-finite':>10}")
    for (backend, precision), parts in collected.items():
        per_image = {k: torch.cat([part[k] for part in parts]) for k in parts[0]}
        stats = aggregate(per_image)
        worst = int(per_image["nmae"].nan_to_num(nan=float("inf")).argmax())
        row = {
            "timestamp": timestamp,
            "model": Path(args.model).name,
            "backend": backend,
            "precision": precision,
            "reference": "pytorch fp32",
            "image_list": args.images,
            "run_id": args.run_id,
            **stats,
            "worst_image": Path(paths[worst]).name,
        }
        append_csv(Path(args.out), row)
        print(f"{backend + ' ' + precision:<22} {stats['absrel_mean']:>9.6f} {stats['absrel_worst']:>9.6f} "
              f"{stats['delta1_mean']:>8.5f} {stats['nmae_mean']:>9.6f} {stats['pearson_mean']:>9.6f} "
              f"{stats['nonfinite_px']:>10}")
    print(f"\nAppended {len(collected)} rows to {args.out}")


if __name__ == "__main__":
    main()
