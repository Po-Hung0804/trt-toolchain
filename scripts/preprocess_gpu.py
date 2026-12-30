"""
Letterbox pre-processing on the GPU, and a check that it matches the CPU version.

letterbox_into() does resize, gray padding, BGR -> RGB, HWC -> CHW and /255 in PyTorch on the image's device.
Geometry is the same as letterbox() in quantize_int8.py and Ultralytics' LetterBox.

Why the pixels are not bit-identical: OpenCV resizes uint8 images with fixed-point weights and rounds the result
to uint8, PyTorch interpolates in float32. The sample positions are the same (half-pixel centers, no antialiasing),
so rounding the float result back to whole gray levels leaves differences of about 1 level. Images that need no
resize (longest side already 640, common in COCO) are identical.

Usage (inside the container, from /workspace/proj):
  python scripts/preprocess_gpu.py --num-images 200
  python scripts/preprocess_gpu.py --num-images 200 --source-long-side 1500
(Do not use a width of 1920 for this check: at exactly 1/3 every sample falls on a pixel center and nothing is
interpolated.)
"""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from quantize_int8 import letterbox

GRAY = 114


def letterbox_geometry(h, w, size):
    # resized height/width and the top/left padding, same rounding as letterbox()
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    return nh, nw, (size - nh) // 2, (size - nw) // 2


def letterbox_into(out, img):
    """img: HWC uint8 BGR tensor. out: 3 x size x size float tensor on the same device, overwritten in place
    (it can be a slice of the engine's input buffer, which saves a copy)."""
    h, w = img.shape[:2]
    nh, nw, top, left = letterbox_geometry(h, w, out.shape[-1])
    x = img.permute(2, 0, 1).flip(0).float()  # HWC -> CHW, BGR -> RGB
    if (nh, nw) != (h, w):
        x = F.interpolate(x[None], size=(nh, nw), mode="bilinear", align_corners=False)[0].round_()
    out.fill_(GRAY / 255)
    out[:, top : top + nh, left : left + nw] = x.div_(255)
    return out


def preprocess_cpu_into(out, img):
    # CPU reference: OpenCV letterbox, then RGB planes in float32. out is a 3 x size x size float32 array.
    boxed = letterbox(img, out.shape[-1])
    for c in range(3):
        # dtype keeps the division in float32; plain boxed / 255.0 would go through a slower float64 copy
        np.divide(boxed[:, :, 2 - c], 255, out=out[c], dtype=np.float32)
    return out


def pick_images(list_path, n, scan=500):
    # n images spread evenly over the aspect ratios of the first `scan` listed images
    from PIL import Image  # reads only the header, much faster than decoding

    paths = Path(list_path).read_text().split()[: max(scan, n)]
    assert paths, f"no images listed in {list_path} (run split_coco.py first)"

    def ratio(path):
        with Image.open(path) as im:
            return im.width / im.height

    paths.sort(key=ratio)
    n = min(n, len(paths))
    return [paths[i] for i in np.linspace(0, len(paths) - 1, n).round().astype(int)]


def load_image(path, long_side=0, size=None):
    # COCO images are at most 640 px. Enlarge them to a longest side, or to an exact (width, height) camera frame.
    import cv2

    img = cv2.imread(path)
    assert img is not None, f"cannot read {path}"
    if size:  # fill the frame without distortion, then crop the center
        w, h = size
        r = max(w / img.shape[1], h / img.shape[0])
        img = cv2.resize(img, (max(w, round(img.shape[1] * r)), max(h, round(img.shape[0] * r))),
                         interpolation=cv2.INTER_CUBIC)
        top, left = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
        img = img[top : top + h, left : left + w].copy()  # contiguous, like a decoded frame
    elif long_side:
        r = long_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=r, fy=r, interpolation=cv2.INTER_CUBIC)
    return img


def match_detections(a, b, iou_min=0.5):
    """Greedy one-to-one matching of two N x 6 (xyxy, conf, class) arrays: same class, highest IoU first.
    Returns [(row in a, row in b, IoU)]."""
    if not len(a) or not len(b):
        return []
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2:4] - x[:, :2]).prod(-1)  # noqa: E731
    iou = inter / (area(a)[:, None] + area(b)[None] - inter)
    iou[a[:, None, 5] != b[None, :, 5]] = 0
    pairs = []
    while iou.max() >= iou_min:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        pairs.append((int(i), int(j), float(iou[i, j])))
        iou[i, :] = iou[:, j] = 0
    return pairs


def compare_detections(a, b):
    pairs = match_detections(a, b)
    missed = [a[i, 4] for i in set(range(len(a))) - {p[0] for p in pairs}]
    missed += [b[j, 4] for j in set(range(len(b))) - {p[1] for p in pairs}]
    return {
        "det_cpu": len(a),
        "det_gpu": len(b),
        "matched": len(pairs),
        "min_iou": round(min((p[2] for p in pairs), default=1.0), 4),
        "max_conf_diff": round(max((abs(float(a[i, 4] - b[j, 4])) for i, j, _ in pairs), default=0.0), 4),
        # an unmatched box just above the threshold only crossed it; a confident one would be a real difference
        "max_unmatched_conf": round(float(max(missed, default=0.0)), 4),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", default="models/yolo11n_fp16.engine")
    p.add_argument("--images", default="data/coco/splits/eval.txt", help="txt file listing images")
    p.add_argument("--num-images", type=int, default=50)
    p.add_argument("--source-long-side", type=int, default=0, help="enlarge sources to this size first (0 = as is)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    p.add_argument("--out", default="results/preprocess_check.csv")
    args = p.parse_args()

    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.nms import non_max_suppression

    from bench import append_csv
    from bench_cuda_graph import EngineRunner
    from bench_trt import load_engine

    assert torch.cuda.is_available(), "CUDA not available: did you run the container with --gpus all?"

    runner = EngineRunner(load_engine(Path(args.engine)), batch=1)
    size = runner.d_in.shape[-1]
    ultra = LetterBox((size, size), auto=False)

    def detect(x):
        runner.d_in.copy_(x)
        torch.cuda.current_stream().synchronize()  # the engine runs on its own stream
        runner.enqueue()
        runner.stream.synchronize()
        # The default NMS time limit silently drops boxes when the first call is slow
        det = non_max_suppression(runner.d_out.clone(), args.conf, args.iou, max_time_img=10.0)[0]
        return det[:, :6].cpu().numpy()

    timestamp = datetime.now().isoformat(timespec="seconds")
    rows = []
    for path in pick_images(args.images, args.num_images):
        img = load_image(path, args.source_long_side)
        cpu = torch.from_numpy(preprocess_cpu_into(np.empty((3, size, size), np.float32), img)).cuda()
        gpu = letterbox_into(torch.empty_like(cpu), torch.from_numpy(img).cuda())
        nh, nw, top, left = letterbox_geometry(*img.shape[:2], size)
        # statistics over the image area only, so the gray border does not dilute them
        diff = ((cpu - gpu).abs() * 255)[:, top : top + nh, left : left + nw]
        rows.append({
            "timestamp": timestamp,
            "image": Path(path).name,
            "src_w": img.shape[1],
            "src_h": img.shape[0],
            "resized_w": nw,
            "resized_h": nh,
            "resized": (nh, nw) != img.shape[:2],
            "same_as_ultralytics": bool(np.array_equal(ultra(image=img), letterbox(img, size))),
            "mean_diff": round(float(diff.mean()), 4),
            "max_diff": round(float(diff.max()), 2),
            "pct_changed": round(100 * float((diff > 0.5).float().mean()), 2),
            "border_equal": bool(((cpu - gpu).abs().sum() * 255 - diff.sum()).abs() < 1.0),
            **compare_detections(detect(cpu), detect(gpu)),
        })
        append_csv(Path(args.out), rows[-1])

    print("differences in gray levels (0-255), GPU vs. OpenCV letterbox")
    print(f"{'image':<18}{'source':>11}{'resized':>9}{'mean':>8}{'max':>6}{'changed':>9}{'det c/g/match':>15}"
          f"{'min IoU':>9}{'conf diff':>11}")
    for r in rows[:20]:
        print(f"{r['image']:<18}{r['src_w']:>6}x{r['src_h']:<4}{r['resized_w']:>5}x{r['resized_h']:<3}"
              f"{r['mean_diff']:>8}{r['max_diff']:>6}{r['pct_changed']:>8}%"
              f"{r['det_cpu']:>7}/{r['det_gpu']}/{r['matched']:<4}{r['min_iou']:>9}{r['max_conf_diff']:>11}")
    if len(rows) > 20:
        print(f"... {len(rows) - 20} more in {args.out}")

    print(f"\nCPU letterbox identical to Ultralytics on {sum(r['same_as_ultralytics'] for r in rows)} of {len(rows)} images")
    # Separate groups: images without a resize are trivially identical and would hide the interpolation differences
    for label, group in (("resized", [r for r in rows if r["resized"]]),
                         ("not resized", [r for r in rows if not r["resized"]])):
        if not group:
            print(f"{label}: no images")
            continue
        total = {k: sum(r[k] for r in group) for k in ("det_cpu", "det_gpu", "matched")}
        print(f"{label}: {len(group)} images, max pixel difference {max(r['max_diff'] for r in group)}, "
              f"pixels changed {np.mean([r['pct_changed'] for r in group]):.1f}%\n"
              f"  detections: CPU {total['det_cpu']}, GPU {total['det_gpu']}, matched {total['matched']}; "
              f"min IoU {min(r['min_iou'] for r in group)}, max confidence difference "
              f"{max(r['max_conf_diff'] for r in group)}, most confident unmatched box "
              f"{max(r['max_unmatched_conf'] for r in group)}")
    print(f"Appended {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
