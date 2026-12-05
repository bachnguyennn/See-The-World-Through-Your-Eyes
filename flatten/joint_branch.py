"""Choose the tilt sign (b0 / b1) of every frame of a capture at once, from the reflections themselves.

For a static camera and room, each frame's cornea reflects the same scene. With the right poses, a scene
point seen in one frame's cornea must appear, with the same colour, where another frame's cornea
reflects it; a wrong pose rotates a frame's reflections by about 2x its tilt and breaks that agreement.
So for every pair of frames and every pair of branches we
  1. take frame i's cornea pixels and their reflected rays w (pose i),
  2. place the scene points along them at a distance D from the eye (default: the eye-camera distance),
  3. find with the exact inverse map where frame j's cornea reflects those points (pose j), and
  4. correlate the colours (zero-mean NCC on lightly blurred images, both directions averaged).
The labelling with the highest mean pairwise agreement wins.

That pixel-to-pixel comparison (--compare pixels) needs poses accurate to about a degree. On real photos
with half the limbus hidden they are often off by several degrees, so the default (--compare panorama)
maps each frame onto one camera-frame sky (scene at infinity), blurs it by --blur-deg and compares the
panoramas, without the iris subtraction (see --remove-iris). On the EyeNeRF capture_1 that agreed with where the toys appear (7/7 frames that the toys
decide); the pixel comparison did not. Both get 30/30 on the synthetic sets. This needs no anatomy or landmarks, unlike
the single-image MediaPipe cue, which is reported next to it for comparison.

The iris texture moves with the eye and would dominate the comparison on dark, textured irises with a
faint reflection, so with >= 3 frames it is estimated (median over frames in eye coordinates) and
subtracted first.

Frames whose limbus fit is unreliable (< 30 % of the limbus visible) are left out; they can be passed
to flatten_eye.py afterwards with the branch of their neighbours.

Example (EyeNeRF capture)
    python flatten/joint_branch.py data/captured_data/capture_1/*.tif \\
        --transforms data/captured_data/capture_1/transforms.json --out data/results/real/capture_1_joint
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))

from geometry import CorneaModel, EyePose, Intrinsics, ellipse_signed_value, inverse_map, pose_candidates, reflected_directions, shrink_ellipse, unit  # noqa: E402

RIM_PX = 2.0


@dataclass
class Frame:
    name: str
    img: np.ndarray  # float RGB, lightly blurred; a crop around the eye whose (0, 0) is photo pixel `offset`
    ellipse: np.ndarray  # photo coordinates
    cands: dict  # "b0", "b1" -> EyePose
    aperture: np.ndarray | None = None  # same crop as img
    info: dict = field(default_factory=dict)
    iris: "IrisTexture | None" = None  # subtracted before comparing, when estimated
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))

    @classmethod
    def cropped(cls, name, img, ellipse, cands, aperture=None, info=None, blur: float = 1.5, margin: float = 1.4) -> "Frame":
        """Keep only the eye: full EyeNeRF frames are 5472 x 3080 and would cost ~400 MB each."""
        H, W = img.shape[:2]
        r = int(np.ceil(margin * ellipse[2]))
        x0, y0 = max(int(ellipse[0]) - r, 0), max(int(ellipse[1]) - r, 0)
        x1, y1 = min(int(ellipse[0]) + r + 1, W), min(int(ellipse[1]) + r + 1, H)
        crop = np.stack([ndi.gaussian_filter(img[y0:y1, x0:x1, k], blur) for k in range(3)], -1).astype(np.float32)
        ap = None if aperture is None else aperture[y0:y1, x0:x1].copy()
        return cls(name, crop, np.asarray(ellipse, float), cands, ap, info or {}, None, np.array([x0, y0], float))

    def eye_coords(self, uv: np.ndarray) -> np.ndarray:
        """Photo coords -> unit-disc coords of the eye: the limbus ellipse is un-stretched along its own
        axes and rotated back, so the iris keeps its orientation from frame to frame."""
        cx, cy, a, b, th = self.ellipse
        c, s = np.cos(th), np.sin(th)
        d = uv - [cx, cy]
        x, y = (d[:, 0] * c + d[:, 1] * s) / a, (-d[:, 0] * s + d[:, 1] * c) / b
        return np.c_[x * c - y * s, x * s + y * c]

    def valid_uv(self, uv: np.ndarray) -> np.ndarray:
        ok = ellipse_signed_value(shrink_ellipse(self.ellipse, RIM_PX), uv[:, 0], uv[:, 1]) < 0
        loc = uv - self.offset
        ok &= (loc[:, 0] >= 0) & (loc[:, 1] >= 0) & (loc[:, 0] < self.img.shape[1]) & (loc[:, 1] < self.img.shape[0])
        if self.aperture is not None:
            j = np.clip(np.floor(loc[:, 0]).astype(int), 0, self.aperture.shape[1] - 1)
            i = np.clip(np.floor(loc[:, 1]).astype(int), 0, self.aperture.shape[0] - 1)
            ok &= self.aperture[i, j]
        return ok

    def sample(self, uv: np.ndarray, residual: bool = True) -> np.ndarray:
        c = [uv[:, 1] - self.offset[1] - 0.5, uv[:, 0] - self.offset[0] - 0.5]
        col = np.stack([ndi.map_coordinates(self.img[..., k], c, order=1, mode="nearest") for k in range(3)], -1)
        if residual and self.iris is not None:
            col = col - self.iris(self.eye_coords(uv))
        return col

    def cornea_pixels(self, max_n: int = 4000) -> np.ndarray:
        """Continuous coords of (a regular subsample of) the trusted cornea pixels."""
        e = self.ellipse
        r = int(np.ceil(e[2])) + 1
        ii, jj = np.mgrid[int(e[1]) - r : int(e[1]) + r + 1, int(e[0]) - r : int(e[0]) + r + 1]
        uv = np.c_[jj.ravel() + 0.5, ii.ravel() + 0.5]
        uv = uv[self.valid_uv(uv)]
        step = max(1, int(np.ceil(np.sqrt(len(uv) / max_n))))
        if step > 1:  # regular grid subsample keeps the coverage even
            keep = ((uv[:, 0] - 0.5).astype(int) % step == 0) & ((uv[:, 1] - 0.5).astype(int) % step == 0)
            uv = uv[keep]
        return uv


class IrisTexture:
    """The part of the cornea image that moves with the eye, not with the room: the per-pixel median over
    frames in eye coordinates (polar grid on the unit disc). Reflections shift across the cornea as the
    head moves, so with enough frames they drop out of the median and the iris and pupil remain."""

    def __init__(self, frames: list[Frame], n_rho: int = 40, n_phi: int = 160):
        self.n_rho, self.n_phi = n_rho, n_phi
        rho = (np.arange(n_rho) + 0.5) / n_rho
        phi = (np.arange(n_phi) + 0.5) / n_phi * 2 * np.pi
        R, P = np.meshgrid(rho, phi, indexing="ij")
        q = np.c_[(R * np.cos(P)).ravel(), (R * np.sin(P)).ravel()]
        stack = []
        for f in frames:
            uv = self._to_photo(f, q)
            col = f.sample(uv, residual=False)
            col[~f.valid_uv(uv)] = np.nan
            stack.append(col)
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)  # rim cells no frame covers
            self.tex = np.nanmedian(np.stack(stack), 0).reshape(n_rho, n_phi, 3)
        self.tex = np.where(np.isnan(self.tex), np.nanmean(self.tex, (0, 1)), self.tex)

    @staticmethod
    def _to_photo(f: Frame, q: np.ndarray) -> np.ndarray:
        cx, cy, a, b, th = f.ellipse
        c, s = np.cos(th), np.sin(th)
        x, y = q[:, 0] * c + q[:, 1] * s, -q[:, 0] * s + q[:, 1] * c
        x, y = x * a, y * b
        return np.c_[cx + x * c - y * s, cy + x * s + y * c]

    def __call__(self, q: np.ndarray) -> np.ndarray:
        rho = np.clip(np.hypot(q[:, 0], q[:, 1]) * self.n_rho - 0.5, 0, self.n_rho - 1)
        phi = (np.arctan2(q[:, 1], q[:, 0]) % (2 * np.pi)) / (2 * np.pi) * self.n_phi - 0.5
        return np.stack([ndi.map_coordinates(self.tex[..., k], [rho, phi], order=1, mode="grid-wrap") for k in range(3)], -1)


def remove_iris(frames: list[Frame]) -> None:
    """Estimate the iris texture from all frames and have every frame subtract it (needs >= 3 frames)."""
    tex = IrisTexture(frames)
    for f in frames:
        f.iris = tex


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def agreement(fi: Frame, bi: str, fj: Frame, bj: str, intr: Intrinsics, cornea: CorneaModel, dist: float | None,
              min_pts: int = 150) -> tuple[float, int]:
    """NCC between frame i's cornea colours and frame j's colours at the same scene points (i -> j)."""
    uv = fi.cornea_pixels()
    pi, pj = fi.cands[bi], fj.cands[bj]
    w, X, ok = reflected_directions(pi, intr, cornea, uv[:, 0], uv[:, 1])
    uv, w, X = uv[ok], w[ok], X[ok]
    D = float(np.linalg.norm(pi.apex)) if dist is None else dist
    if np.isinf(D):
        wj = w
    else:
        wj = unit(X + D * w - pj.apex)
    uvj, okj = inverse_map(pj, intr, cornea, wj)
    okj &= fj.valid_uv(uvj)
    if okj.sum() < min_pts:
        return np.nan, int(okj.sum())
    return ncc(fi.sample(uv[okj]), fj.sample(uvj[okj])), int(okj.sum())


def pair_scores(frames: list[Frame], intr, cornea, dist) -> np.ndarray:
    """S[i, j, bi, bj] = symmetric agreement of frame i with branch bi and frame j with branch bj."""
    n = len(frames)
    S = np.full((n, n, 2, 2), np.nan)
    B = ("b0", "b1")
    for i, j in itertools.combinations(range(n), 2):
        for a, b in itertools.product(range(2), range(2)):
            s1, _ = agreement(frames[i], B[a], frames[j], B[b], intr, cornea, dist)
            s2, _ = agreement(frames[j], B[b], frames[i], B[a], intr, cornea, dist)
            s = np.nanmean([s1, s2]) if not (np.isnan(s1) and np.isnan(s2)) else np.nan
            S[i, j, a, b] = S[j, i, b, a] = s
    return S


def objective(S: np.ndarray, lab: np.ndarray) -> float:
    n = len(lab)
    v = [S[i, j, lab[i], lab[j]] for i, j in itertools.combinations(range(n), 2)]
    v = [x for x in v if not np.isnan(x)]
    return float(np.mean(v)) if v else np.nan


def choose(S: np.ndarray) -> tuple[np.ndarray, float, list[dict]]:
    """Best labelling (exhaustive up to 16 frames, else coordinate ascent from the best pairwise start),
    its objective, and per-frame margins (objective drop when only that frame is flipped)."""
    n = S.shape[0]
    if n <= 16:
        best, best_v = None, -np.inf
        for bits in range(2 ** (n - 1)):  # fix frame 0's label first, then try both for frame 0 too
            for f0 in (0, 1):
                lab = np.array([f0] + [(bits >> k) & 1 for k in range(n - 1)])
                v = objective(S, lab)
                if v > best_v:
                    best, best_v = lab, v
    else:
        best = np.zeros(n, int)
        best_v = objective(S, best)
        changed = True
        while changed:
            changed = False
            for k in range(n):
                t = best.copy()
                t[k] ^= 1
                v = objective(S, t)
                if v > best_v + 1e-12:
                    best, best_v, changed = t, v, True
    margins = []
    for k in range(n):
        t = best.copy()
        t[k] ^= 1
        margins.append({"flip_this_frame": best_v - objective(S, t)})
    flipped = objective(S, 1 - best)
    return best, best_v, margins + [{"flip_all": best_v - flipped}]


def panorama(f: Frame, branch: str, intr: Intrinsics, cornea: CorneaModel, width: int, height: int) -> np.ndarray:
    """Equirectangular view of what the cornea reflects (as render.render_panorama), from the crop."""
    from render import panorama_directions

    pose = f.cands[branch]
    uv, ok = inverse_map(pose, intr, cornea, panorama_directions(pose, width, height))
    ok &= f.valid_uv(uv)
    out = np.zeros((len(uv), 3))
    out[ok] = f.sample(uv[ok], residual=False)
    return out.reshape(height, width, 3)


def sky_directions(width: int, height: int) -> np.ndarray:
    """Equirectangular grid of unit directions in the camera frame, centred on the direction back to the
    camera (-z), latitude up the image (-y). The same grid for every frame, so panoramas compare directly."""
    lon = (np.arange(width) + 0.5) / width * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(height) + 0.5) / height * np.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), -np.cos(lat) * np.cos(lon)], -1).reshape(-1, 3)


def panorama_scores(frames: list[Frame], intr, cornea, blur_deg: float = 6.0, width: int = 256, min_px: int = 200) -> np.ndarray:
    """S[i, j, bi, bj] from whole panoramas: each frame's reflection is mapped onto one camera-frame sky
    (scene at infinity) for both branches, blurred by blur_deg so that pose errors of several degrees
    (common when only part of the limbus is visible) do not destroy the agreement, then compared by NCC
    where both cover. Coarser than pair_scores but much more tolerant; it agreed with the toy check on
    the EyeNeRF capture where pair_scores did not."""
    height = width // 2
    dirs = sky_directions(width, height)
    s = blur_deg / (360.0 / width)
    P = {}
    for k, f in enumerate(frames):
        for b in ("b0", "b1"):
            uv, ok = inverse_map(f.cands[b], intr, cornea, dirs)
            ok &= f.valid_uv(uv)
            im = np.zeros((len(uv), 3))
            im[ok] = f.sample(uv[ok])  # minus the iris texture, if remove_iris() estimated one
            im, m = im.reshape(height, width, 3), ok.reshape(height, width).astype(float)
            w = ndi.gaussian_filter(m, s, mode=("nearest", "wrap"))
            im = np.stack([ndi.gaussian_filter(im[..., c] * m, s, mode=("nearest", "wrap")) for c in range(3)], -1) / np.maximum(w, 1e-6)[..., None]
            P[k, b] = (im, w > 0.5)
    n = len(frames)
    S = np.full((n, n, 2, 2), np.nan)
    B = ("b0", "b1")
    for i, j in itertools.combinations(range(n), 2):
        for a, b in itertools.product(range(2), range(2)):
            (A, ma), (C, mc) = P[i, B[a]], P[j, B[b]]
            m = ma & mc
            if m.sum() >= min_px:
                S[i, j, a, b] = S[j, i, b, a] = ncc(A[m], C[m])
    return S


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    cam = ap.add_mutually_exclusive_group(required=True)
    cam.add_argument("--transforms", type=Path)
    cam.add_argument("--fx", type=float)
    ap.add_argument("--scene-info", type=Path)
    ap.add_argument("--init", choices=["mediapipe", "region"], default="mediapipe")
    ap.add_argument("--eye", choices=["auto", "image_left", "image_right"], default="auto")
    ap.add_argument("--mp-model")
    ap.add_argument("--scene-distance", default="camera",
                    help="mm from the eye at which reflected scene points are placed: 'camera' (default, the "
                         "eye-camera distance), a number, or 'inf'")
    ap.add_argument("--compare", choices=["panorama", "pixels"], default="panorama",
                    help="panorama (default): compare blurred whole-sky panoramas, tolerant of pose errors of several "
                         "degrees (real photos); pixels: map cornea pixels frame to frame (sharper, needs accurate poses)")
    ap.add_argument("--blur-deg", type=float, default=6.0, help="panorama blur for --compare panorama")
    ap.add_argument("--remove-iris", choices=["auto", "yes", "no"], default="auto",
                    help="subtract the iris texture estimated across frames (needs >= 3). auto: yes for --compare "
                         "pixels, no for panorama. When the head barely moves (EyeNeRF capture_1) the reflection stays "
                         "put on the cornea, the median absorbs it and the subtraction removes the signal; use yes "
                         "only when reflections move a lot across the cornea between frames")
    ap.add_argument("--panorama", default="1024x512", help="WxH of the panoramas written for the chosen branches, or 'none'")
    args = ap.parse_args()

    from PIL import Image

    from flatten_eye import load_image
    from limbus import RELIABLE_COVERAGE, EdgeParams, locate_eye_region, refine_limbus
    from render import to_uint8

    cornea = CorneaModel.from_scene_info(args.scene_info) if args.scene_info else CorneaModel()
    dist = None if args.scene_distance == "camera" else float(args.scene_distance)
    args.out.mkdir(parents=True, exist_ok=True)

    frames, skipped = [], {}
    intr = None
    for path in args.images:
        img = load_image(path)
        H, W = img.shape[:2]
        if intr is None:
            intr = Intrinsics.from_transforms(args.transforms) if args.transforms else Intrinsics.from_focal(args.fx, W, H)
        if (intr.width, intr.height) != (W, H):
            sys.exit(f"{path.name} is {W}x{H} but the intrinsics are for {intr.width}x{intr.height}")
        info, aperture = {}, None
        try:
            if args.init == "mediapipe":
                from mediapipe_adapter import choose_branch, eyeball_centre_image, fit_photo_eye

                eye, aperture, fit = fit_photo_eye(img, args.eye, args.mp_model)
            else:
                fit = refine_limbus(img, locate_eye_region(img), EdgeParams(), "region")
                eye = None
        except RuntimeError as ex:
            skipped[path.stem] = str(ex)
            print(f"{path.stem}: skipped ({ex})")
            continue
        cov = fit.extra.get("angular_coverage", 1.0)
        info["limbus_coverage"] = cov
        if cov < RELIABLE_COVERAGE:
            skipped[path.stem] = f"only {100 * cov:.0f} % of the limbus visible: unreliable fit"
            print(f"{path.stem}: skipped ({skipped[path.stem]})")
            continue
        cands = pose_candidates(fit.ellipse, intr, cornea)
        if eye is not None:
            ch = choose_branch(cands, eyeball_centre_image(eye, cornea, 3.0), intr, cornea, eye.iris_radius / cornea.limbus_radius)
            info["mediapipe_cue"] = {"branch": ch["branch"], "p_correct": ch["p_correct"]}
        info["tilt_deg"] = cands["b0"].to_dict(cornea)["tilt_from_line_of_sight_deg"]
        frames.append(Frame.cropped(path.stem, img, fit.ellipse, cands, aperture, info))
        del img, aperture
        print(f"{path.stem}: limbus {100 * cov:.0f} % visible, tilt {info['tilt_deg']:.1f} deg" +
              (f", MediaPipe cue {info['mediapipe_cue']['branch']} (p {info['mediapipe_cue']['p_correct']:.2f})" if "mediapipe_cue" in info else ""))

    if len(frames) < 2:
        sys.exit("need at least two frames with a reliable limbus fit")
    if len(frames) >= 3 and (args.remove_iris == "yes" or (args.remove_iris == "auto" and args.compare == "pixels")):
        remove_iris(frames)
    S = panorama_scores(frames, intr, cornea, args.blur_deg) if args.compare == "panorama" else pair_scores(frames, intr, cornea, dist)
    lab, best_v, margins = choose(S)
    B = ("b0", "b1")
    report = {
        "compare": args.compare,
        "blur_deg": args.blur_deg if args.compare == "panorama" else None,
        "scene_distance": args.scene_distance if args.compare == "pixels" else "inf",
        "iris_removed": frames[0].iris is not None,
        "objective_mean_ncc": best_v,
        "flip_all_margin": margins[-1]["flip_all"],
        "frames": {},
        "skipped": skipped,
        "pair_scores": {f"{frames[i].name}|{frames[j].name}": {f"{B[a]}{B[b]}": (None if np.isnan(S[i, j, a, b]) else round(float(S[i, j, a, b]), 4))
                                                               for a in range(2) for b in range(2)}
                        for i, j in itertools.combinations(range(len(frames)), 2)},
    }
    print(f"\njoint choice (mean pairwise NCC {best_v:.3f}; flipping every frame costs {margins[-1]['flip_all']:.3f}):")
    sheet = []
    for k, f in enumerate(frames):
        b = B[lab[k]]
        m = margins[k]["flip_this_frame"]
        cue = f.info.get("mediapipe_cue")
        report["frames"][f.name] = {"branch": b, "margin": m, **f.info}
        print(f"  {f.name}: {b}  (margin {m:+.3f})" + (f"  MediaPipe cue {cue['branch']} p {cue['p_correct']:.2f}" + (" - disagrees" if cue["branch"] != b else "") if cue else ""))
        if args.panorama != "none":
            pw, ph = (int(x) for x in args.panorama.lower().split("x"))
            pano = panorama(f, b, intr, cornea, pw, ph)
            Image.fromarray(to_uint8(pano)).save(args.out / f"{f.name}_{b}_panorama.png")
            sheet.append(to_uint8(pano))
    if sheet:
        Image.fromarray(np.concatenate(sheet, 0)).save(args.out / "panoramas_chosen.png")
    (args.out / "joint_branch.json").write_text(json.dumps(report, indent=2))
    small = [f.name for k, f in enumerate(frames) if margins[k]["flip_this_frame"] < 0.02]
    if small:
        print(f"note: small margins for {', '.join(small)} - their reflections barely distinguish the branches")
    print(f"\nnext: python flatten/flatten_eye.py <image> ... --branch <branch above>   (joint_branch.json in {args.out})")


if __name__ == "__main__":
    main()
