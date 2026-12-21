"""
split coco val3017 into a calibration set and an evaluation set that never overlap

INT8 calibration looks at real images to pick each layer's value range. 
If those images also used to measure mAP, the INT8 score would be optimistidc, so they are held out.
Every variant (PyTorch, TF32, FP16, INT8) is then evaluated on the same remaining images.

Usage :
    python scripts/split_data.py   # default 500 calibration/ 4500 evalution
    python scripts/split_data.py --claib 1000  
"""

import argparse
import random
from pathlib import Path
 
 
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coco", default="data/coco")
    p.add_argument("--calib", type=int, default=500, help="images reserved for INT8 calibration")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
 
    root = Path(args.coco).resolve()
    imgs = sorted((root / "images" / "val2017").glob("*.jpg"))
    assert imgs, f"no images in {root / 'images' / 'val2017'}"
    assert 0 < args.calib < len(imgs)
 
    random.Random(args.seed).shuffle(imgs)
    calib, evals = sorted(imgs[: args.calib]), sorted(imgs[args.calib :])
    assert not set(calib) & set(evals)
 
    out = root / "splits"
    out.mkdir(exist_ok=True)
    (out / "calib.txt").write_text("\n".join(map(str, calib)) + "\n")
    (out / "eval.txt").write_text("\n".join(map(str, evals)) + "\n")
    print(f"calibration {len(calib)} -> {out / 'calib.txt'}")
    print(f"evaluation  {len(evals)} -> {out / 'eval.txt'}")
 
 
if __name__ == "__main__":
    main()