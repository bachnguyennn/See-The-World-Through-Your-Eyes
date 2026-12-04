"""Flatten the corneal reflection in one eye photo into views of what the eye sees.

image -> limbus ellipse -> 3D eye pose (two tilt branches) -> flattened perspective views,
an equirectangular panorama and pose.json (limbus centre, apex and eyeball centre in mm, gaze).

A single limbus ellipse fixes the tilt of the eye but not its sign: two mirror-image poses fit
equally well. Without a cue to choose between them (a face, for MediaPipe, is the planned cue) the
default --branch both writes the outputs of both into b0/ and b1/. One of them is right; the other
is rotated by about 2.9x the eye's tilt. --branch frontal assumes the eye looks straight at the
camera instead (error about 1.45x the tilt, never the worst case).

Examples
    # synthetic frame, rendered into the dataset's 9 ground-truth cameras
    .venv-diffusion/Scripts/python.exe flatten/flatten_eye.py data/synth_mirror/images/frame_000.tif \
        --transforms data/synth_mirror/transforms_train.json --scene-info data/synth_mirror/scene_info.json \
        --views data/synth_mirror/transforms_test.json --out out/frame_000

    # any photo with a known focal length in pixels; views look back at the camera and along the gaze
    .venv-diffusion/Scripts/python.exe flatten/flatten_eye.py eye.png --fx 9000 --roi 1040,810,100 --out out/eye
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from geometry import CorneaModel, Intrinsics, pose_candidates, shrink_ellipse, weak_perspective  # noqa: E402
from limbus import EdgeParams, LimbusFit, locate_eye_region, mask_ellipse, refine_limbus, to_float_rgb  # noqa: E402
from render import default_views, fill_nearest, render_panorama, render_view, to_uint8, views_from_transforms  # noqa: E402

RIM_PX = 2.0


def load_image(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile  # Pillow would read 16-bit RGB TIFFs as 8-bit

        return to_float_rgb(tifffile.imread(path))
    from PIL import Image

    return to_float_rgb(np.asarray(Image.open(path).convert("RGB")))


def draw_overlay(img: np.ndarray, fit: LimbusFit | None, ellipse: np.ndarray, coarse, path: Path, scale: int = 2) -> None:
    """Crop around the limbus with the coarse circle (yellow), edge inliers (green), outliers (red)
    and the fitted ellipse (cyan)."""
    from PIL import Image, ImageDraw

    cx, cy, a = ellipse[0], ellipse[1], ellipse[2]
    half = int(1.6 * a)
    x0, y0 = int(cx) - half, int(cy) - half
    x1, y1 = x0 + 2 * half, y0 + 2 * half
    H, W = img.shape[:2]
    crop = np.ones((2 * half, 2 * half, 3))
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    crop[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = img[sy0:sy1, sx0:sx1]
    im = Image.fromarray(to_uint8(crop)).resize((2 * half * scale, 2 * half * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    to_px = lambda u, v: ((u - x0) * scale, (v - y0) * scale)  # noqa: E731  continuous coords -> overlay pixels

    def poly(e, n=360):
        t = np.linspace(0, 2 * np.pi, n)
        c, s = np.cos(e[4]), np.sin(e[4])
        u = e[0] + e[2] * np.cos(t) * c - e[3] * np.sin(t) * s
        v = e[1] + e[2] * np.cos(t) * s + e[3] * np.sin(t) * c
        return [to_px(a_, b_) for a_, b_ in zip(u, v)]

    if coarse:
        d.line(poly([coarse[0], coarse[1], coarse[2], coarse[2], 0.0]), fill=(255, 210, 0), width=1)
    if fit is not None:
        for (u, v), ok in zip(fit.points, fit.inliers):
            x, y = to_px(u, v)
            d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=(0, 200, 0) if ok else (230, 0, 0))
    d.line(poly(ellipse), fill=(0, 220, 255), width=1)
    im.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    cam = ap.add_mutually_exclusive_group(required=True)
    cam.add_argument("--transforms", type=Path, help="nerfstudio transforms json with fl_x (principal point = image centre)")
    cam.add_argument("--fx", type=float, help="focal length in pixels (principal point = image centre)")
    ap.add_argument("--scene-info", type=Path, help="scene_info.json with cornea_model_m (default: R 7.8 mm, e 0.5, height 2.18 mm)")
    ap.add_argument("--limbus-radius", type=float, help="limbus radius in mm for the pose (default: the cornea model's rim, 5.52 mm)")
    ap.add_argument("--init", choices=["region", "ellseg", "roi", "mask"], default="region",
                    help="coarse eye location: dark-region finder (default), EllSeg network, --roi, or fit to --mask")
    # Next round: an --init mediapipe front end for real photos (eye location + tilt-sign cue).
    ap.add_argument("--roi", help="cx,cy,r coarse limbus circle in pixels (for --init roi)")
    ap.add_argument("--mask", type=Path, help="binary limbus mask PNG (for --init mask)")
    ap.add_argument("--branch", choices=["both", "b0", "b1", "frontal"], default="both")
    ap.add_argument("--views", type=Path, help="render into the cameras of this transforms json (e.g. transforms_test.json)")
    ap.add_argument("--fov", type=float, default=70.0)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--panorama", default="1024x512", help="WxH, or 'none'")
    args = ap.parse_args()

    from PIL import Image

    img = load_image(args.image)
    H, W = img.shape[:2]
    intr = Intrinsics.from_transforms(args.transforms) if args.transforms else Intrinsics.from_focal(args.fx, W, H)
    if (intr.width, intr.height) != (W, H):
        sys.exit(f"image is {W}x{H} but the intrinsics are for {intr.width}x{intr.height}")
    cornea = CorneaModel.from_scene_info(args.scene_info) if args.scene_info else CorneaModel()
    r_limbus = args.limbus_radius or cornea.limbus_radius

    # ---- step 1-2: find and fit the limbus
    fit, coarse, init_note = None, (), args.init
    if args.init == "mask":
        if not args.mask:
            sys.exit("--init mask needs --mask")
        ellipse = mask_ellipse(np.asarray(Image.open(args.mask)) > 0)
    else:
        if args.init == "roi":
            if not args.roi:
                sys.exit("--init roi needs --roi cx,cy,r")
            coarse = tuple(float(v) for v in args.roi.split(","))
        else:
            coarse = locate_eye_region(img)
            if args.init == "ellseg":
                from ellseg_adapter import EllSeg

                es = EllSeg().predict(img, coarse)
                if es["accepted"]:
                    coarse = es["circle"]
                else:
                    init_note = "ellseg rejected (implausible vs the dark-region estimate); used region"
                    print("warning:", init_note)
        fit = refine_limbus(img, coarse, EdgeParams(), init_note)
        ellipse = fit.ellipse

    # ---- step 3: pose candidates
    cands = pose_candidates(ellipse, intr, cornea, r_limbus)
    branches = ["b0", "b1"] if args.branch == "both" else [args.branch]

    # ---- step 4: views and panorama
    args.out.mkdir(parents=True, exist_ok=True)
    fixed_views = views_from_transforms(args.views) if args.views else None
    valid = shrink_ellipse(ellipse, RIM_PX)
    written = {}
    for b in branches:
        pose = cands[b]
        d = args.out / b if len(branches) > 1 else args.out
        d.mkdir(parents=True, exist_ok=True)
        cover = {}
        for v in fixed_views or default_views(pose, args.fov, args.res):
            im, cov = render_view(img, pose, intr, cornea, valid, v)
            Image.fromarray(to_uint8(fill_nearest(im, cov))).save(d / f"{v.name}.png")
            cover[v.name] = round(float(cov.mean()), 4)
        if args.panorama != "none":
            pw, ph = (int(x) for x in args.panorama.lower().split("x"))
            pano, pcov = render_panorama(img, pose, intr, cornea, valid, pw, ph)
            Image.fromarray(to_uint8(pano)).save(d / "panorama.png")
            cover["panorama"] = round(float(pcov.mean()), 4)
        written[b] = {"folder": str(d), "coverage": cover}

    draw_overlay(img, fit, ellipse, coarse, args.out / "overlay.png")
    report = {
        "image": str(args.image),
        "intrinsics": {"fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy, "width": W, "height": H},
        "cornea_model_mm": {"R_apex": cornea.R, "eccentricity": cornea.e, "height": cornea.t_b, "limbus_radius_used": r_limbus},
        "limbus": fit.to_dict() if fit else {"method": "mask", "ellipse_cx_cy_a_b_theta": [float(v) for v in ellipse]},
        "weak_perspective_check": weak_perspective(ellipse, intr, r_limbus),
        "candidates": {k: p.to_dict(cornea) for k, p in cands.items()},
        "outputs": written,
        "note": "b0 and b1 are the two tilt signs that fit the limbus equally well; b0 tilts towards the "
        "ellipse's minor-axis direction with non-negative image y. frontal assumes the eye looks at the camera.",
    }
    (args.out / "pose.json").write_text(json.dumps(report, indent=2))

    c0 = cands["b0"].to_dict(cornea)
    print(f"limbus ellipse: centre ({ellipse[0]:.2f}, {ellipse[1]:.2f}) px, axes {ellipse[2]:.2f} / {ellipse[3]:.2f} px")
    print(f"eye: limbus centre at {c0['distance_mm']:.1f} mm, tilt {c0['tilt_from_line_of_sight_deg']:.1f} deg from the line of sight (sign ambiguous)")
    for b, w in written.items():
        print(f"  {b}: {w['folder']}  coverage {w['coverage']}")
    print(f"pose.json and overlay.png in {args.out}")


if __name__ == "__main__":
    main()
