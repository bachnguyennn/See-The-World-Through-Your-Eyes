"""Evaluate single-image cornea flattening on a synthetic dataset with known eye poses.

For every frame:
  step 2  limbus ellipse from the image (and from the GT mask, optionally EllSeg) against the exact
          projection of the true 3D limbus circle;
  step 3  3D pose candidates from the ellipse against the true pose;
  step 4  flattened views rendered into the dataset's ground-truth cameras and scored with exactly the
          PSNR / SSIM / LPIPS settings of diffusion/evaluate.py (branch blender-synthetic-data).

Conditions (step 4):
  gt            true pose                                   -> upper bound / convention check
  est_oracle    image ellipse, tilt sign chosen with the GT -> what a correct sign cue would give
  est_frontal   image ellipse, gaze = line of sight          -> single answer with no sign cue
  est_wrong     image ellipse, the other tilt sign           -> cost of a wrong sign
  mask_oracle   ellipse from the GT mask, GT sign            -> removes image-edge error
  eyenerf_init  EyeNeRF's initial pose (from the mask)       -> what NeRF training starts from

Example
    .venv-diffusion/Scripts/python.exe flatten/eval_synth.py --data data/synth_mirror \
        --out data/results/synth_mirror/flatten --save-views 0,1,2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from geometry import (  # noqa: E402
    CorneaModel,
    EyePose,
    Intrinsics,
    ellipse_signed_value,
    eyenerf_init_pose,
    pose_candidates,
    project_circle,
    reflected_directions,
    shrink_ellipse,
    unit,
    weak_perspective,
)
from limbus import EdgeParams, locate_eye_region, mask_ellipse, refine_limbus, to_float_rgb  # noqa: E402
from render import fill_nearest, render_view, to_uint8, views_from_transforms  # noqa: E402

CONDITIONS = ["gt", "est_oracle", "est_frontal", "est_wrong", "mask_oracle", "eyenerf_init"]
VIEW_GROUPS = {"centre": ["view_004"], "edge": ["view_001", "view_003", "view_005", "view_007"], "corner": ["view_000", "view_002", "view_006", "view_008"]}
RIM_PX = 2.0  # image points closer than this to the limbus are not trusted


def camera_from_scene_info(s: dict):
    """World -> OpenCV camera rotation and camera position (metres), as the generator built it:
    camera at eye_pos + cam_dist * fwd, looking back at eye_pos, world up +Z."""
    a = s["args"]
    eye = np.array(a["eye_pos"], dtype=np.float64)
    fwd = unit(np.array(a["look_at"]) - eye)
    cam = eye + a["cam_dist"] * fwd
    z = unit(eye - cam)
    x = unit(np.cross(z, [0.0, 0.0, 1.0]))
    y = np.cross(z, x)
    return np.stack([x, y, z]), cam


def gt_pose(frame: dict, R_wc: np.ndarray, cam: np.ndarray, cornea: CorneaModel) -> EyePose:
    g = R_wc @ np.array(frame["gaze_world"])
    apex = np.array(frame["apex_camera_m"]) * 1e3
    # consistency check of the reconstructed camera: rebuild the apex from the world-frame eye centre
    E = R_wc @ (np.array(frame["eye_center_world"]) - cam) * 1e3
    apex_w = E + (cornea.limbus_to_eyeball_centre + cornea.t_b) * unit(g)
    if np.linalg.norm(apex_w - apex) > 1e-3:
        raise AssertionError(f"{frame['frame']}: camera reconstruction off by {np.linalg.norm(apex_w - apex):.4f} mm")
    return EyePose(apex, g, "gt")


def angle_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.sum(unit(u) * unit(v), -1), -1, 1)))


def anisotropy(e: np.ndarray) -> np.ndarray:
    """(a - b) (cos 2θ, sin 2θ): well defined even when a ≈ b, unlike θ."""
    return (e[2] - e[3]) * np.array([np.cos(2 * e[4]), np.sin(2 * e[4])])


class Scorer:
    """PSNR / SSIM / LPIPS exactly as diffusion/evaluate.py computes them."""

    def __init__(self, use_lpips: bool = True):
        self.lpips_fn = None
        if use_lpips:
            import lpips
            import torch

            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(self.device)

    def __call__(self, preds: list[np.ndarray], refs: list[np.ndarray]) -> list[tuple[float, float, float]]:
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity

        out = []
        lp = [np.nan] * len(preds)
        if self.lpips_fn is not None:
            to_t = lambda arr: self.torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).to(self.device) * 2 - 1  # noqa: E731
            with self.torch.no_grad():
                lp = self.lpips_fn(to_t(preds), to_t(refs)).flatten().cpu().numpy().tolist()
        for p, r, l in zip(preds, refs, lp):
            out.append(
                (
                    float(peak_signal_noise_ratio(r, p, data_range=1.0)),
                    float(structural_similarity(r, p, channel_axis=2, data_range=1.0)),
                    float(l),
                )
            )
        return out


def load_rgb_float32(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    from PIL import Image

    img = Image.open(path).convert("RGB")
    if size is not None and img.size != size:
        img = img.resize(size, Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def contact_sheet(rows: list[tuple[str, list[np.ndarray]]], path: Path, tile: int = 160) -> None:
    from PIL import Image, ImageDraw

    ncol = max(len(r[1]) for r in rows)
    label_h = 14
    sheet = Image.new("RGB", (ncol * tile, len(rows) * (tile + label_h)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for ri, (label, imgs) in enumerate(rows):
        y0 = ri * (tile + label_h)
        draw.text((4, y0 + 1), label, fill=(230, 230, 230))
        for ci, im in enumerate(imgs):
            sheet.paste(Image.fromarray(im).resize((tile, tile), Image.BICUBIC), (ci * tile, y0 + label_h))
    sheet.save(path)


# Existing NeRF results scored on each dataset's own GT views (data/results/*, from render_test_views.py).
NERF_RESULTS = {
    "synth_mirror": [
        ("NeRF synth_mirror", "synth_mirror/metrics_nerf.csv"),
        ("NeRF synth_mirror_bound4", "synth_mirror_bound4/metrics.csv"),
        ("NeRF+diffusion bound4", "synth_mirror_bound4/metrics.csv:refined"),
    ],
    "synth_mirror_2": [
        ("NeRF synth_mirror_wide", "synth_mirror_wide/metrics.csv"),
        ("NeRF+diffusion wide", "synth_mirror_wide/metrics.csv:refined"),
    ],
}


def nerf_baselines(results_root: Path, dataset: str) -> list[tuple[str, np.ndarray]]:
    rows = []
    for name, rel in NERF_RESULTS.get(dataset, []):
        file, _, which = rel.partition(":")
        f = results_root / file
        if not f.exists():
            continue
        with open(f, newline="") as fh:
            recs = list(csv.DictReader(fh))
        key = "refined" if which else "nerf"
        rows.append((name, np.array([[float(r[f"{key}_psnr"]), float(r[f"{key}_ssim"]), float(r[f"{key}_lpips"])] for r in recs])))
    return rows


def parse_frames(spec: str | None, n: int) -> list[int]:
    if not spec:
        return list(range(n))
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [i for i in out if 0 <= i < n]


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for v in r])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="synthetic dataset folder (scene_info.json, images/, masks/, gt/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", default=None, help="e.g. 0-9,15 (default: all)")
    ap.add_argument("--save-views", default="0,1,2", help="frame indices whose rendered views are saved as PNGs ('none' for none)")
    ap.add_argument("--pose-only", action="store_true", help="skip rendering (steps 2-3 only)")
    ap.add_argument("--ellseg", action="store_true", help="also evaluate EllSeg as the limbus initialiser")
    ap.add_argument("--no-lpips", action="store_true")
    args = ap.parse_args()

    import tifffile
    from PIL import Image

    data, out = args.data, args.out
    out.mkdir(parents=True, exist_ok=True)
    s = json.loads((data / "scene_info.json").read_text())
    intr = Intrinsics.from_transforms(data / "transforms_train.json")
    cornea = CorneaModel.from_scene_info(data / "scene_info.json")
    R_wc, cam = camera_from_scene_info(s)
    frames = parse_frames(args.frames, len(s["frames"]))
    save = set() if args.save_views.strip().lower() in ("", "none") else set(parse_frames(args.save_views, len(s["frames"])))
    prm = EdgeParams()

    views = [] if args.pose_only else views_from_transforms(data / "transforms_test.json")
    gts = {v.name: load_rgb_float32(data / "gt" / f"{v.name}.png") for v in views}
    scorer = None if args.pose_only else Scorer(not args.no_lpips)
    ellseg = None
    if args.ellseg:
        from ellseg_adapter import EllSeg

        ellseg = EllSeg()

    ell_rows, pose_rows, view_rows, check_rows = [], [], [], []
    t_start = time.time()
    for fi in frames:
        fr = s["frames"][fi]
        name = fr["frame"]
        t0 = time.time()
        raw = tifffile.imread(data / "images" / f"{name}.tif")
        if raw.dtype not in (np.uint8, np.uint16):
            raise TypeError(f"{name}: unexpected TIFF dtype {raw.dtype}")
        img = to_float_rgb(raw)
        mask = np.asarray(Image.open(data / "masks" / f"{name}.png")) > 0

        pose_true = gt_pose(fr, R_wc, cam, cornea)
        L_true = pose_true.limbus_centre(cornea)
        ell_true = project_circle(L_true, pose_true.gaze, cornea.limbus_radius, intr)
        tau_true = pose_true.to_dict(cornea)["tilt_from_line_of_sight_deg"]

        # ---- step 2: limbus ellipses
        fits = {}
        coarse = locate_eye_region(img)
        region_fit = refine_limbus(img, coarse, prm, "region")
        fits["region"] = (region_fit.ellipse, region_fit.inlier_ratio, region_fit.rms, len(region_fit.points))
        fits["mask"] = (mask_ellipse(mask), np.nan, np.nan, np.nan)
        if ellseg is not None:
            es = ellseg.predict(img, coarse)
            fits["ellseg_raw"] = (es["ellipse"], np.nan, np.nan, np.nan)
            if es["accepted"]:
                try:
                    f2 = refine_limbus(img, es["circle"], prm, "ellseg")
                    fits["ellseg_refine"] = (f2.ellipse, f2.inlier_ratio, f2.rms, len(f2.points))
                except RuntimeError as ex:
                    print(f"  {name}: ellseg refine failed: {ex}")
        for m, (e, ir, rms, npts) in fits.items():
            ell_rows.append(
                [name, m, float(np.hypot(*(e[:2] - ell_true[:2]))), 0.5 * (e[2] + e[3]) - 0.5 * (ell_true[2] + ell_true[3]),
                 float(np.linalg.norm(anisotropy(e) - anisotropy(ell_true))), ir, rms, npts, tau_true]
            )

        # convention checks: GT ellipse unprojects to the true pose; mask fit matches the GT ellipse
        c_true = pose_candidates(ell_true, intr, cornea)
        k_best = min(("b0", "b1"), key=lambda k: angle_deg(c_true[k].gaze, pose_true.gaze))
        check_rows.append(
            [name, float(np.linalg.norm(c_true[k_best].apex - pose_true.apex)), float(angle_deg(c_true[k_best].gaze, pose_true.gaze)),
             float(np.hypot(*(fits["mask"][0][:2] - ell_true[:2])))]
        )

        # ---- step 3: poses
        cand = pose_candidates(fits["region"][0], intr, cornea)
        k_or = min(("b0", "b1"), key=lambda k: angle_deg(cand[k].gaze, pose_true.gaze))
        k_wr = "b1" if k_or == "b0" else "b0"
        mcand = pose_candidates(fits["mask"][0], intr, cornea)
        k_mor = min(("b0", "b1"), key=lambda k: angle_deg(mcand[k].gaze, pose_true.gaze))
        conditions = {
            "gt": (pose_true, ell_true),
            "est_oracle": (cand[k_or], fits["region"][0]),
            "est_frontal": (cand["frontal"], fits["region"][0]),
            "est_wrong": (cand[k_wr], fits["region"][0]),
            "mask_oracle": (mcand[k_mor], fits["mask"][0]),
            "eyenerf_init": (eyenerf_init_pose(mask, intr, cornea), fits["mask"][0]),
        }
        wp = weak_perspective(fits["region"][0], intr, cornea.limbus_radius)

        # reflection-direction field error over the true cornea pixels
        ii, jj = np.nonzero(mask)
        uu, vv = jj + 0.5, ii + 0.5
        keep = ellipse_signed_value(shrink_ellipse(ell_true, RIM_PX), uu, vv) < 0
        uu, vv = uu[keep], vv[keep]
        r_true, _, ok_true = reflected_directions(pose_true, intr, cornea, uu, vv)
        los = unit(L_true)
        for cname, (pose, _) in conditions.items():
            r_c, _, ok_c = reflected_directions(pose, intr, cornea, uu, vv)
            both = ok_true & ok_c
            ang = angle_deg(r_c[both], r_true[both]) if both.any() else np.array([np.nan])
            dL = pose.limbus_centre(cornea) - L_true
            pd = pose.to_dict(cornea)
            pose_rows.append(
                [name, cname, tau_true, pd["tilt_from_line_of_sight_deg"], float(angle_deg(pose.gaze, pose_true.gaze)),
                 float(np.linalg.norm(dL)), float(np.linalg.norm(dL - (dL @ los) * los)), float(dL @ los),
                 float(np.linalg.norm(pose.apex - pose_true.apex)), float(np.median(ang)), float(np.percentile(ang, 90)),
                 wp["distance_mm"], wp["tilt_deg"]]
            )

        # ---- step 4: views
        if not args.pose_only:
            rendered = {}
            for cname, (pose, ell) in conditions.items():
                valid = shrink_ellipse(ell, RIM_PX)
                rendered[cname] = [render_view(img, pose, intr, cornea, valid, v) for v in views]
            common = [cov for _, cov in rendered["gt"]]
            for cname in conditions:
                preds = [to_uint8(fill_nearest(im, cov)) for im, cov in rendered[cname]]
                predf = [p.astype(np.float32) / 255.0 for p in preds]
                scores = scorer(predf, [gts[v.name] for v in views])
                for v, p, (ps, ss, lp), (_, cov), cm in zip(views, predf, scores, rendered[cname], common):
                    g = gts[v.name]
                    mse = float(np.mean((g[cm] - p[cm]) ** 2)) if cm.any() else np.nan
                    view_rows.append([name, cname, v.name, ps, ss, lp, 10 * np.log10(1.0 / mse) if mse > 0 else np.inf, float(cov.mean())])
                if fi in save:
                    d = out / cname / name
                    d.mkdir(parents=True, exist_ok=True)
                    for v, pimg in zip(views, preds):
                        Image.fromarray(pimg).save(d / f"{v.name}.png")
            if fi in save:
                sheet_rows = [("GT", [to_uint8(gts[v.name]) for v in views])]
                sheet_rows += [(c, [to_uint8(fill_nearest(im, cov)) for im, cov in rendered[c]]) for c in conditions]
                contact_sheet(sheet_rows, out / f"contact_{name}.png")
        print(
            f"{name}: tilt {tau_true:4.1f} deg | ellipse centre err {ell_rows[-len(fits)][2]:.2f} px | "
            f"oracle gaze err {angle_deg(cand[k_or].gaze, pose_true.gaze):.2f} deg | {time.time() - t0:.1f}s",
            flush=True,
        )

    # ---- outputs
    write_csv(out / "ellipse_errors.csv", ["frame", "method", "centre_err_px", "mean_radius_err_px", "anisotropy_err_px", "inlier_ratio", "rms_px", "edge_points", "true_tilt_deg"], ell_rows)
    write_csv(out / "pose_errors.csv", ["frame", "condition", "true_tilt_deg", "est_tilt_deg", "gaze_err_deg", "limbus_err_mm", "lateral_err_mm", "depth_err_mm", "apex_err_mm", "refl_dir_err_median_deg", "refl_dir_err_p90_deg", "weakpersp_distance_mm", "weakpersp_tilt_deg"], pose_rows)
    write_csv(out / "convention_checks.csv", ["frame", "gt_ellipse_unproject_apex_err_mm", "gt_ellipse_unproject_gaze_err_deg", "mask_fit_centre_err_px"], check_rows)
    if view_rows:
        write_csv(out / "view_metrics.csv", ["frame", "condition", "view", "psnr", "ssim", "lpips", "psnr_common_covered", "coverage"], view_rows)

    lines = summarise(ell_rows, pose_rows, view_rows, check_rows, views, gts, scorer, data, out)
    lines.append(f"\n{len(frames)} frame(s) in {time.time() - t_start:.0f}s")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def summarise(ell_rows, pose_rows, view_rows, check_rows, views, gts, scorer, data: Path, out: Path) -> list[str]:
    L = []
    chk = np.array([r[1:] for r in check_rows], dtype=np.float64)
    L.append("Convention checks (max over frames)")
    L.append(f"  GT ellipse -> unprojected apex err {chk[:, 0].max():.2e} mm, gaze err {chk[:, 1].max():.2e} deg; mask-fit centre err {chk[:, 2].max():.3f} px")

    L.append("\nStep 2 - limbus ellipse vs exact projection of the true limbus")
    L.append(f"  {'method':<14} {'centre err px (med/max)':>24} {'mean-radius err px (med)':>25} {'anisotropy err px (med/max)':>28} {'inliers':>8}")
    methods = list(dict.fromkeys(r[1] for r in ell_rows))
    for m in methods:
        a = np.array([r[2:8] for r in ell_rows if r[1] == m], dtype=np.float64)
        L.append(f"  {m:<14} {np.median(a[:, 0]):>11.3f} / {a[:, 0].max():<10.3f} {np.median(a[:, 1]):>+25.3f} {np.median(a[:, 2]):>14.3f} / {a[:, 2].max():<11.3f} {np.nanmedian(a[:, 3]) if not np.all(np.isnan(a[:, 3])) else float('nan'):>8.3f}")

    L.append("\nStep 3 - pose vs truth (limbus-centre error split along / across the line of sight)")
    L.append(f"  {'condition':<13} {'gaze err deg (med/p90/max)':>27} {'lateral mm (med)':>17} {'depth mm (med)':>15} {'refl-dir err deg (med/p90)':>27}")
    for c in CONDITIONS:
        a = np.array([r[4:11] for r in pose_rows if r[1] == c], dtype=np.float64)
        if not len(a):
            continue
        L.append(f"  {c:<13} {np.median(a[:, 0]):>9.2f} / {np.percentile(a[:, 0], 90):5.2f} / {a[:, 0].max():6.2f} {np.median(a[:, 2]):>17.3f} {np.median(a[:, 3]):>+15.2f} {np.median(a[:, 5]):>14.2f} / {np.median(a[:, 6]):6.2f}")
    est = np.array([[r[2], r[3]] for r in pose_rows if r[1] == "est_oracle"], dtype=np.float64)
    L.append(f"  true tilt {est[:, 0].min():.1f}-{est[:, 0].max():.1f} deg; weak-perspective cross-check in pose_errors.csv")

    if not view_rows:
        return L
    L.append("\nStep 4 - flattened views vs GT (metrics as diffusion/evaluate.py; mean over frames x 9 views)")
    L.append(f"  {'condition':<22} {'PSNR':>7} {'SSIM':>7} {'LPIPS':>7}   {'PSNR med':>8} {'PSNR covered*':>13} {'coverage':>9}")
    per = {}
    for c in CONDITIONS:
        a = np.array([r[3:8] for r in view_rows if r[1] == c], dtype=np.float64)
        per[c] = a
        L.append(f"  {c:<22} {a[:, 0].mean():7.2f} {a[:, 1].mean():7.3f} {np.nanmean(a[:, 2]):7.3f}   {np.median(a[:, 0]):8.2f} {np.mean(a[np.isfinite(a[:, 3]), 3]):13.2f} {a[:, 4].mean():9.3f}")
    coin = 0.5 * (per["est_oracle"] + per["est_wrong"])
    L.append(f"  {'50/50 tilt-sign guess':<22} {coin[:, 0].mean():7.2f} {coin[:, 1].mean():7.3f} {np.nanmean(coin[:, 2]):7.3f}   (expected value of est_oracle / est_wrong)")
    # resolution-only reference: GT downsampled to the cornea's effective resolution and back up
    from PIL import Image

    lowres = []
    for v in views:
        g = Image.fromarray(to_uint8(gts[v.name]))
        lowres.append(np.asarray(g.resize((85, 85), Image.BICUBIC).resize((v.width, v.height), Image.BICUBIC), dtype=np.float32) / 255.0)
    lr = np.array(scorer(lowres, [gts[v.name] for v in views]))
    L.append(f"  {'gt_lowres (reference)':<22} {lr[:, 0].mean():7.2f} {lr[:, 1].mean():7.3f} {np.nanmean(lr[:, 2]):7.3f}   (GT blurred to ~85 px across: resolution loss only)")
    for name, arr in nerf_baselines(data.parent / "results", data.name):
        L.append(f"  {name:<22} {arr[:, 0].mean():7.2f} {arr[:, 1].mean():7.3f} {arr[:, 2].mean():7.3f}")
    L.append("  * PSNR over the pixels the gt condition covers, the same mask for every condition")

    L.append("\n  PSNR by view position (centre / edge / corner):")
    for c in CONDITIONS:
        parts = []
        for grp, names in VIEW_GROUPS.items():
            a = np.array([r[3] for r in view_rows if r[1] == c and r[2] in names], dtype=np.float64)
            parts.append(f"{a.mean():6.2f}")
        L.append(f"  {c:<22} " + " / ".join(parts))

    L.append("\n  est_oracle and est_frontal PSNR by true tilt:")
    tilt = {r[0]: r[2] for r in pose_rows if r[1] == "gt"}
    for lo, hi in [(0, 6), (6, 10), (10, 90)]:
        fr = [f for f, t in tilt.items() if lo <= t < hi]
        if not fr:
            continue
        o = np.mean([r[3] for r in view_rows if r[1] == "est_oracle" and r[0] in fr])
        f_ = np.mean([r[3] for r in view_rows if r[1] == "est_frontal" and r[0] in fr])
        L.append(f"  tilt {lo:>2}-{hi:<2} deg ({len(fr):2d} frames): est_oracle {o:6.2f}  est_frontal {f_:6.2f}")
    return L


if __name__ == "__main__":
    main()
