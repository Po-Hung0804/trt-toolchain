"""
Group a trtexec --dumpProfile output by kind of work, and compare engines. 
"""

import argparse
import re 
from collections import defaultdict
from pathlib import Path

ROW = re.compile(r"\]\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\S.*)$")
MOVE_OPS = {"Move", "Resh", "Slic", "Tran", "Repl", "Copy", "Conc"}
# Quantize steps and activations share one row: TensorRT fuses them into the same kernels, so a
# "quantize" row would also count the SiLU inside those kernels.
CATEGORIES = ["convolution", "pointwise incl. quantize", "data movement", "reformat", "other"]

def classify(name):
    if "Reformatting" in name or "reformat" in name.lower():
        return "reformat"
    if name.startswith("__myl_"):
        body = re.sub(r"_myl\d+_\d+$", "", name[len("__myl_"):])
        ops = re.findall(r"[A-Z][a-z]*", body)
        if ops and set(ops) <= MOVE_OPS:
            return "data movement"
        return "pointwise incl. quantize"
    if "conv" in name.lower():
        return "convolution"
    return "other"

def parse(path):
    rows, total=[], None
    for line in path.read_text(errors="replace").splitlines():
        m=ROW.search(line)
        if not m:
            continue
        avg, name=float(m.group(2)), m.group(5).strip()
        if name == "Total":
            total = avg
            continue
        rows.append((avg, name, classify(name)))
    if not rows:
        raise SystemExit(f"{path}: no profile rows found (was trtexec run with --dumpProfile?)")
    return rows, total if total is not None else sum(r[0] for r in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--top", type=int, default=10, help="slowest layers to list for each file")
    args = p.parse_args()

    parsed = {Path(f).stem: parse(Path(f)) for f in args.files}

    print(f"{'category':<28}" + "".join(f"{k[-18:]:>26}" for k in parsed))
    for cat in CATEGORIES:
        cells = []
        for rows, total in parsed.values():
            ms = sum(r[0] for r in rows if r[2] == cat)
            n = sum(1 for r in rows if r[2] == cat)
            cells.append(f"{ms:7.3f} ms {100 * ms / total:5.1f}% ({n:3d})" if n else f"{'–':>24}")
        print(f"{cat:<28}" + "".join(f"{c:>26}" for c in cells))
    print(f"{'total (sum of layers)':<28}" + "".join(f"{t:>14.3f} ms{'':>9}" for _, t in parsed.values()))

    for key, (rows, total) in parsed.items():
        print(f"\nslowest {args.top} layers in {key}:")
        for avg, name, cat in sorted(rows, reverse=True)[: args.top]:
            print(f"  {avg:7.4f} ms {100 * avg / total:5.1f}%  [{cat[:12]:<12}] {name[:90]}")


if __name__ == "__main__":
    main()