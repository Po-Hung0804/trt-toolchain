"""
Shared parts of the Depth Anything V2 pipeline: model loading, preprocessing, agreement metrics.

Input contract, identical for every backend (PyTorch, ONNX, TensorRT):
    "images"  float32 RGB in [0, 1], (batch, 3, 518, 518)
    "depth"   relative inverse depth (larger = closer), (batch, 518, 518), >= 0, no physical unit
ImageNet normalization happens INSIDE the model, as its first operation. It is exported with the
graph, so no backend can be fed differently normalized pixels, and its cost is in every latency number.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MODEL_DIR = "models/depth_anything_v2_small"
IMGSZ = 518  # 37 x 37 patches of 14 px: the grid the position embeddings were trained on
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Ratio metrics skip pixels where the reference is below this fraction of the image's largest value
MIN_REF_FRACTION = 0.01


class DepthModel(nn.Module):
    """images in [0, 1] -> depth map, with ImageNet normalization as the first operation."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, images):
        return self.net(pixel_values=(images - self.mean) / self.std).predicted_depth


def load_model(model_dir=MODEL_DIR, attn="sdpa"):
    from transformers import AutoModelForDepthEstimation

    net = AutoModelForDepthEstimation.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    # All attention is in the DINOv2 backbone. Set it there and read it back: the outer model does
    # not declare SDPA support, so asking for it at load time might not reach the backbone.
    net.backbone.set_attn_implementation(attn)
    used = net.backbone.config._attn_implementation
    assert used == attn, f"asked for {attn} attention, backbone uses {used}"
    return DepthModel(net).eval().requires_grad_(False)


def set_tf32(enabled):
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


""" preprocessing """

def preprocess(img_bgr, size=IMGSZ) -> np.ndarray:
    # Shorter side to `size`, then center crop: a square input with the true aspect ratio and no
    # padding, which would put fake flat regions in the depth map. The cost: a 640x480 image loses 25%
    # of its width, while the model's own processor keeps the full frame (518x686). Resizing is bicubic
    # like that processor's, but OpenCV does not antialias, so shrinking a large image aliases more.
    import cv2

    h, w = img_bgr.shape[:2]
    r = size / min(h, w)
    nh, nw = max(size, round(h * r)), max(size, round(w * r))
    img = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    top, left = (nh - size) // 2, (nw - size) // 2
    img = img[top : top + size, left : left + size, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
    return np.ascontiguousarray(img, dtype=np.float32) / 255.0


def read_list(list_path, n=0) -> list[str]:
    # n > 0: n images spread evenly over the list instead of its first n
    paths = [p for p in Path(list_path).read_text().splitlines() if p.strip()]
    assert paths, f"no images listed in {list_path} (run split_coco.py first)"
    if 0 < n < len(paths):
        paths = [paths[i * len(paths) // n] for i in range(n)]
    return paths


class ImageList(torch.utils.data.Dataset):
    def __init__(self, paths, size=IMGSZ):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import cv2

        img = cv2.imread(self.paths[i])
        assert img is not None, f"cannot read {self.paths[i]}"
        return torch.from_numpy(preprocess(img, self.size))


""" agreement metrics """

def agreement(ref, out, min_ref_fraction=MIN_REF_FRACTION) -> dict[str, torch.Tensor]:
    """Compare two batches of depth maps (N, H, W); returns one value per image for each metric.

    No scale/shift alignment: both maps come from the same weights, so a scale error is a real error.
    The output ends in a ReLU, so the farthest pixels (sky) can be exactly 0, where a ratio means
    nothing. AbsRel and delta1 therefore use only pixels with ref >= min_ref_fraction * max(ref)
    ("coverage" is the share kept). NMAE and correlation use every pixel, so errors there still show.
    A non-finite output is counted and treated as 0, i.e. as a large error, never dropped.
    """
    ref, out = ref.flatten(1).double(), out.flatten(1).double()
    assert ref.shape == out.shape, f"shape mismatch {tuple(ref.shape)} vs {tuple(out.shape)}"
    assert torch.isfinite(ref).all(), "reference has non-finite values"
    finite = torch.isfinite(out)
    out = torch.where(finite, out, 0.0)

    err = (ref - out).abs()
    peak = ref.amax(1, keepdim=True)
    valid = (ref >= min_ref_fraction * peak) & (ref > 0)
    count = valid.sum(1)  # 0 for an all-zero reference -> nan below, not a perfect score
    absrel = torch.where(valid, err / ref.clamp_min(1e-12), 0.0).sum(1) / count
    ratio = torch.maximum(ref / out.clamp_min(1e-12), out / ref.clamp_min(1e-12))
    delta1 = (valid & (ratio < 1.25)).sum(1) / count

    r, o = ref - ref.mean(1, keepdim=True), out - out.mean(1, keepdim=True)
    # nan for a constant map: correlation is undefined there
    pearson = (r * o).sum(1) / (r.square().sum(1) * o.square().sum(1)).sqrt()

    return {
        "absrel": absrel,
        "delta1": delta1,
        "nmae": err.mean(1) / (peak[:, 0] - ref.amin(1)),  # error as a share of the image's depth range
        "pearson": pearson,
        "coverage": count / ref.shape[1],
        "nonfinite_px": (~finite).sum(1),
    }


def aggregate(per_image: dict[str, torch.Tensor]) -> dict:
    """Mean over images plus the worst image, so one broken image cannot hide in an average."""
    m = {k: v.double() for k, v in per_image.items()}
    defined = torch.isfinite(torch.stack([m[k] for k in ("absrel", "delta1", "nmae", "pearson")])).all(0)
    n = int(defined.sum())
    row = {"images": len(defined), "undefined_images": len(defined) - n,
           "nonfinite_px": int(m["nonfinite_px"].sum())}
    pick = lambda k, f: round(float(f(m[k][defined])), 6) if n else float("nan")  # noqa: E731
    return {
        **row,
        "absrel_mean": pick("absrel", torch.mean),
        "absrel_worst": pick("absrel", torch.max),
        "delta1_mean": pick("delta1", torch.mean),
        "delta1_worst": pick("delta1", torch.min),
        "nmae_mean": pick("nmae", torch.mean),
        "pearson_mean": pick("pearson", torch.mean),
        "pearson_worst": pick("pearson", torch.min),
        "coverage_mean": pick("coverage", torch.mean),
        "coverage_worst": pick("coverage", torch.min),  # low = that image's ratio metrics rest on few pixels
    }
