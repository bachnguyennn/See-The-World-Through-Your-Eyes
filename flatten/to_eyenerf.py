"""Put our limbus fits into an EyeNeRF transforms file, so EyeNeRF trains on them.

EyeNeRF builds each frame's cornea from frame["ellipse_params"] = [cx, cy, rx, ry, angle] (pixels; only
the centre and rx are used) and learns the eye rotation during training. This replaces those entries
with the limbus ellipses that flatten_eye.py fitted (pose.json), for the frames we have, and can drop
the frames we judged unreliable.

A capture's transforms file has one entry per eye per image ("order": left_eye / right_eye). Our fit is
for one eye, so it replaces the entry of the same image whose centre is nearest ours (and refuses if
none is within --max-shift px: that would be the other eye or a different crop).

    python flatten/to_eyenerf.py data/captured_data/captured_data/capture_1/transforms_train.json \\
        data/results/real/capture_1_b0 --drop DSC00188-Enhanced-NR DSC00192-Enhanced-NR \\
        --out data/captured_data/captured_data/capture_1_ours/transforms_train.json

Copy (or link) the images and masks next to the new file, or keep it in the original folder under
another name and point EyeNeRF's --data at a folder that has it as transforms_train.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def convert(transforms: dict, results: Path, drop: list[str], max_shift: float) -> tuple[dict, list[str]]:
    fits = {}
    for p in sorted(results.glob("*/pose.json")) + sorted(results.glob("*/*/pose.json")):
        e = json.loads(p.read_text())["limbus"]["ellipse_cx_cy_a_b_theta"]
        fits.setdefault(Path(json.loads(p.read_text())["image"].replace("\\", "/")).stem, e)
    out, log = dict(transforms), []
    frames = [f for f in transforms["frames"] if Path(f["file_path"]).stem not in drop]
    log += [f"dropped {Path(f['file_path']).stem} ({f.get('order', '?')})" for f in transforms["frames"] if Path(f["file_path"]).stem in drop]
    for stem, (cx, cy, a, b, th) in fits.items():
        cands = [f for f in frames if Path(f["file_path"]).stem == stem and "ellipse_params" in f]
        if not cands:
            log.append(f"{stem}: not in the transforms file, skipped")
            continue
        d = [np.hypot(f["ellipse_params"][0] - cx, f["ellipse_params"][1] - cy) for f in cands]
        k = int(np.argmin(d))
        if d[k] > max_shift:
            log.append(f"{stem}: nearest eye entry is {d[k]:.0f} px away (> {max_shift}); left unchanged")
            continue
        f = cands[k]
        old = f["ellipse_params"]
        # EyeNeRF's rx is the horizontal half-extent of the iris; ours is the ellipse's half-axes and angle.
        rx = float(np.hypot(a * np.cos(th), b * np.sin(th)))
        ry = float(np.hypot(a * np.sin(th), b * np.cos(th)))
        f["ellipse_params"] = [float(cx), float(cy), rx, ry, float(th)]
        f["ellipse_params_eyenerf_original"] = old
        log.append(f"{stem} ({f.get('order', '?')}): centre moved {d[k]:.1f} px, rx {old[2]:.1f} -> {rx:.1f}")
    out["frames"] = frames
    return out, log


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transforms", type=Path, help="EyeNeRF transforms_train.json of the capture")
    ap.add_argument("results", type=Path, help="folder with flatten_eye.py outputs (one sub-folder per image)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--drop", nargs="*", default=[], help="image names (without extension) to leave out")
    ap.add_argument("--max-shift", type=float, default=40.0)
    args = ap.parse_args()
    t = json.loads(args.transforms.read_text())
    out, log = convert(t, args.results, args.drop, args.max_shift)
    print("\n".join(log))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}: {len(out['frames'])} frames")


if __name__ == "__main__":
    main()
