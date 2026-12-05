"""Self-checks for the flatten package (plain asserts; run with the .venv-diffusion python).

    .venv-diffusion/Scripts/python.exe flatten/selftest.py
"""

from __future__ import annotations

import ast
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from geometry import (  # noqa: E402
    CorneaModel,
    EyePose,
    Intrinsics,
    cornea_normals,
    ellipse_signed_value,
    inverse_map,
    project_circle,
    ray_cornea_intersect,
    pose_candidates,
    reflected_directions,
    shrink_ellipse,
    unit,
    unproject_ellipse,
    weak_perspective,
)
from limbus import EdgeParams, photo_edge_params, refine_limbus  # noqa: E402
from mediapipe_adapter import EyeObservation, choose_branch, eyeball_centre_image  # noqa: E402
from joint_branch import Frame, choose, pair_scores, panorama_scores, remove_iris  # noqa: E402
from render import make_view, render_view  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(1)
INTR = Intrinsics.from_focal(9277.78, 2000, 1334)
CORNEA = CorneaModel()
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def random_pose(max_off_deg=10.0, max_tilt_deg=30.0, dist=(400.0, 600.0)) -> EyePose:
    off, az = np.radians(rng.uniform(0, max_off_deg)), rng.uniform(0, 2 * np.pi)
    L = rng.uniform(*dist) * np.array([np.sin(off) * np.cos(az), np.sin(off) * np.sin(az), np.cos(off)])
    los = unit(-L)
    a1 = unit(np.cross(los, [0, 0, 1.0]))
    a2 = np.cross(los, a1)
    tilt, az2 = np.radians(rng.uniform(0, max_tilt_deg)), rng.uniform(0, 2 * np.pi)
    g = np.cos(tilt) * los + np.sin(tilt) * (np.cos(az2) * a1 + np.sin(az2) * a2)
    return EyePose.from_limbus(L, g, CORNEA)


def test_eyenerf_parity() -> None:
    """Our numpy ports against the original torch functions, lifted out of eyenerf_datamanager.py
    with ast so that nerfstudio is never imported."""
    import torch

    src_path = REPO / "eyenerf" / "eyenerf" / "eyenerf_datamanager.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    wanted = {"unpack_pts_xyz", "compute_cornea_normals", "batched_ray_ellipse_intersection"}
    mod = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted], type_ignores=[])
    ns = {"torch": torch}
    exec(compile(mod, str(src_path), "exec"), ns)
    n = 10000
    o = np.tile([0.3, -0.2, -500.0], (n, 1)) + rng.normal(0, 1, (n, 3))
    tgt = np.c_[rng.uniform(-7, 7, (n, 2)), np.zeros(n)]
    d = unit(tgt - o)
    pts_t, ts_t, mask_t = ns["batched_ray_ellipse_intersection"](torch.from_numpy(o), torch.from_numpy(d))
    nrm_t = ns["compute_cornea_normals"](pts_t)
    X, t, valid = ray_cornea_intersect(o, d, CORNEA)
    same_mask = np.array_equal(mask_t.numpy(), valid)
    err_p = np.abs(pts_t.numpy() - X[valid]).max()
    err_n = np.abs(nrm_t.numpy() - cornea_normals(X[valid], CORNEA)).max()
    check("eyenerf parity", same_mask and err_p < 1e-9 and err_n < 1e-9, f"{valid.sum()} hits, masks equal={same_mask}, max point diff {err_p:.1e} mm, normal diff {err_n:.1e}")


def test_unprojection() -> None:
    worst_c = worst_n = 0.0
    for _ in range(2000):
        pose = random_pose(25, 45, (300, 700))
        L = pose.limbus_centre(CORNEA)
        e = project_circle(L, pose.gaze, CORNEA.limbus_radius, INTR)
        cands = unproject_ellipse(e, CORNEA.limbus_radius, INTR)
        worst_c = max(worst_c, min(np.linalg.norm(c.centre - L) for c in cands))
        worst_n = max(worst_n, min(np.degrees(np.arccos(np.clip(c.normal @ pose.gaze, -1, 1))) for c in cands))
    check("unprojection round trip", worst_c < 1e-6 and worst_n < 1e-4, f"2000 poses (<=25 deg off-axis, <=45 deg tilt): worst centre {worst_c:.1e} mm, normal {worst_n:.1e} deg")
    # weak perspective (the pasted formulas) agrees for centred eyes with a measurable tilt
    worst_d = worst_t = 0.0
    for _ in range(300):
        pose = random_pose(0.5, 40, (400, 600))
        tau = pose.to_dict(CORNEA)["tilt_from_line_of_sight_deg"]
        if tau < 5:
            continue
        L = pose.limbus_centre(CORNEA)
        wp = weak_perspective(project_circle(L, pose.gaze, CORNEA.limbus_radius, INTR), INTR, CORNEA.limbus_radius)
        worst_d = max(worst_d, abs(wp["distance_mm"] / np.linalg.norm(L) - 1))
        worst_t = max(worst_t, abs(wp["tilt_deg"] - tau))
    check("weak perspective agrees", worst_d < 2e-3 and worst_t < 0.3, f"centred eyes, tilt >= 5 deg: distance within {100 * worst_d:.3f} %, tilt within {worst_t:.3f} deg")


def test_sphere_and_apex() -> None:
    sphere = CorneaModel(R=7.8, e=0.0, t_b=2.0)
    o = np.array([0.0, 0.0, -500.0])
    d = unit(np.c_[rng.uniform(-4, 4, (500, 2)), np.full(500, 500.0)])
    X, _, valid = ray_cornea_intersect(o, d, sphere)
    n_ok = np.abs(cornea_normals(X[valid], sphere) - unit(X[valid] - [0, 0, 7.8])).max()
    on_sphere = np.abs(np.linalg.norm(X[valid] - [0, 0, 7.8], axis=1) - 7.8).max()
    pose = EyePose([0.0, 0.0, 500.0], [0.0, 0.0, -1.0])
    r, _, _ = reflected_directions(pose, INTR, CORNEA, np.array([INTR.cx]), np.array([INTR.cy]))
    check("sphere case and apex", n_ok < 1e-12 and on_sphere < 1e-9 and np.allclose(r[0], [0, 0, -1]),
          f"sphere normals diff {n_ok:.1e}, on-surface {on_sphere:.1e} mm, apex reflection {np.round(r[0], 6)}")


def test_inverse_of_forward() -> None:
    worst = 0.0
    for _ in range(20):
        pose = random_pose(5, 15)
        e = project_circle(pose.limbus_centre(CORNEA), pose.gaze, CORNEA.limbus_radius, INTR)
        th = rng.uniform(0, 2 * np.pi, 2000)
        rr = np.sqrt(rng.uniform(0, 0.95, 2000))
        u = e[0] + rr * e[3] * np.cos(th)
        v = e[1] + rr * e[3] * np.sin(th)
        r, _, ok = reflected_directions(pose, INTR, CORNEA, u, v)
        uv, ok2 = inverse_map(pose, INTR, CORNEA, r[ok])
        worst = max(worst, np.abs(uv[ok2] - np.c_[u, v][ok]).max())
        assert ok2.all()
    check("inverse map undoes forward map", worst < 1e-6, f"20 poses x 2000 pixels: worst {worst:.1e} px")


def test_direction_colour_round_trip() -> None:
    """Paint each cornea pixel with the colour of its reflected direction (rgb = 0.5 + 0.5 w), flatten
    with the same pose and decode: every output pixel must show its own viewing direction."""
    pose = random_pose(3, 12)
    e = project_circle(pose.limbus_centre(CORNEA), pose.gaze, CORNEA.limbus_radius, INTR)
    x0, y0 = int(e[0] - 130), int(e[1] - 130)
    ii, jj = np.mgrid[y0 : y0 + 260, x0 : x0 + 260]
    u, v = jj.ravel() + 0.5, ii.ravel() + 0.5
    img = np.ones((INTR.height, INTR.width, 3))
    r, _, ok = reflected_directions(pose, INTR, CORNEA, u, v)
    inside = ok & (ellipse_signed_value(e, u, v) < 0)
    img[ii.ravel()[inside], jj.ravel()[inside]] = 0.5 + 0.5 * r[inside]
    view = make_view("t", -pose.apex, fov_deg=70, width=256, height=256)
    out, cov = render_view(img, pose, INTR, CORNEA, shrink_ellipse(e, 2.0), view)
    dec = unit(2 * out.reshape(-1, 3)[cov.ravel()] - 1)
    ang = np.degrees(np.arccos(np.clip(np.sum(dec * view.directions()[cov.ravel()], -1), -1, 1)))
    check("direction-colour round trip", np.median(ang) < 0.05 and np.percentile(ang, 99) < 0.2 and cov.mean() > 0.95,
          f"coverage {cov.mean():.3f}, decoded direction error median {np.median(ang):.4f} deg, p99 {np.percentile(ang, 99):.4f} deg")


def test_limbus_fit() -> None:
    """Anti-aliased synthetic limbus: textured interior, white sclera, two clipped arcs, noise."""
    H = W = 600
    e_true = np.array([301.3, 297.8, 104.6, 102.1, 0.6])
    ss = 4  # supersampling for anti-aliasing
    yy, xx = np.mgrid[0:H * ss, 0:W * ss]
    u, v = (xx + 0.5) / ss, (yy + 0.5) / ss
    inside = ellipse_signed_value(e_true, u, v) < 0
    tex = 0.62 + 0.12 * np.sin(u / 9.0) * np.cos(v / 13.0) + 0.06 * np.sin((u + v) / 5.0)
    ang = np.arctan2(v - e_true[1], u - e_true[0])
    clipped = ((ang > 0.3) & (ang < 0.9)) | ((ang > 2.5) & (ang < 3.0))  # bright reflections touching the rim
    near_rim = ellipse_signed_value(e_true, u, v) > -0.25
    val = np.where(inside, np.where(clipped & near_rim, 1.0, tex), 1.0)
    img = val.reshape(H, ss, W, ss).mean((1, 3))
    img = np.clip(img + rng.normal(0, 0.01, img.shape), 0, 1)
    img = np.repeat(img[..., None], 3, -1)
    fit = refine_limbus(img, (e_true[0] + 14, e_true[1] - 9, 0.8 * e_true[2]), EdgeParams())
    e = fit.ellipse
    dc = np.hypot(*(e[:2] - e_true[:2]))
    da, db = e[2] - e_true[2], e[3] - e_true[3]
    check("limbus fit (synthetic disc)", dc < 0.1 and abs(da) < 0.15 and abs(db) < 0.15,
          f"centre err {dc:.3f} px, a err {da:+.3f}, b err {db:+.3f} px, inliers {fit.inlier_ratio:.2f} of {len(fit.points)}")


def test_limbus_under_eyelids() -> None:
    """Photo-like eye (grey-white sclera, textured iris, pupil, skin lids with a lash line) whose lids
    hide the top and bottom of the limbus. The eye-opening polygon is jittered like MediaPipe's."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi

    H, W, ss = 400, 520, 3
    a, tau = 40.0, 20.0
    e_true = np.array([260.4, 199.7, a, a * np.cos(np.radians(tau)), 0.15])
    cx, cy = e_true[:2]
    half_w, open_frac = 2.6 * a, 0.9
    yy, xx = np.mgrid[0:H * ss, 0:W * ss]
    u, v = (xx + 0.5) / ss, (yy + 0.5) / ss
    t = np.clip((u - cx) / half_w, -1, 1)
    up = cy - open_frac * a * (1 - t**2) - 0.15 * a
    lo = cy + 0.8 * open_frac * a * (1 - t**2) + 0.1 * a
    val = np.where(ellipse_signed_value(e_true, u, v) < 0, 0.36 + 0.07 * np.sin(np.arctan2(v - cy, u - cx) * 23), 0.80 - 0.06 * np.abs(t))
    val = np.where(np.hypot(u - cx, v - cy) < 0.35 * a, 0.08, val)
    val = np.where((v < up) | (v > lo) | (np.abs(u - cx) > half_w), 0.70, val)
    val = np.where(np.abs(v - up) < 2.0, 0.15, val)
    img = np.clip(val.reshape(H, ss, W, ss).mean((1, 3)) + rng.normal(0, 0.01, (H, W)), 0, 1)
    img = np.repeat(img[..., None], 3, -1) * np.array([1.0, 0.93, 0.88])
    ts = np.linspace(-1, 1, 9)
    poly = [(cx + q * half_w, cy - open_frac * a * (1 - q**2) - 0.15 * a) for q in ts]
    poly += [(cx + q * half_w, cy + 0.8 * open_frac * a * (1 - q**2) + 0.1 * a) for q in ts[::-1][1:-1]]
    poly = np.array(poly) + rng.normal(0, 0.03 * a, (len(poly), 2))
    m = Image.new("1", (W, H), 0)
    ImageDraw.Draw(m).polygon([(x - 0.5, y - 0.5) for x, y in poly], fill=1)
    aperture = ndi.distance_transform_edt(np.asarray(m, bool)) > 0.06 * a
    coarse = (cx + 2.0, cy - 1.5, 0.93 * a)
    try:
        refine_limbus(img, coarse, EdgeParams())
        old = "fit"
    except RuntimeError:
        old = "fail"
    fit = refine_limbus(img, coarse, photo_edge_params(img, coarse, aperture), "mediapipe", aperture)
    e = fit.ellipse
    dc = np.hypot(*(e[:2] - e_true[:2]))
    dt = np.degrees(np.arccos(min(e[3] / e[2], 1.0))) - tau
    check("limbus under eyelids (photo params + eye mask)", dc < 0.5 and abs(dt) < 1.5,
          f"{100 * fit.extra['angular_coverage']:.0f} % of the limbus visible: centre err {dc:.2f} px, tilt err {dt:+.2f} deg "
          f"(the synthetic-data defaults {old} on this eye)")


def test_tilt_sign_cue() -> None:
    """Simulated MediaPipe cue: corners' midpoint = eyeball centre moved 0-6 mm out of the face (the
    adapter assumes 3), +-0.7 mm anatomical scatter, 1 mm landmark noise, head turned up to 25 deg and
    its direction known to 5 deg. Checks accuracy at 10 deg tilt and that p_correct is calibrated."""
    intr = Intrinsics.from_focal(6000, 4000, 3000)

    def rot(maxdeg):
        ax = unit(rng.normal(size=3))
        ang = np.radians(rng.uniform(0, maxdeg))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K

    def trial(tilt):
        L = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(350, 700)])
        los = unit(-L)
        a1 = unit(np.cross(los, [0, 1.0, 0]))
        a2 = np.cross(los, a1)
        az = rng.uniform(0, 2 * np.pi)
        g = np.cos(np.radians(tilt)) * los + np.sin(np.radians(tilt)) * (np.cos(az) * a1 + np.sin(az) * a2)
        pose = EyePose.from_limbus(L, g, CORNEA)
        cands = pose_candidates(project_circle(L, g, CORNEA.limbus_radius, intr), intr, CORNEA)
        truth = min(("b0", "b1"), key=lambda k: np.linalg.norm(cands[k].gaze - g))
        fwd = rot(25) @ los
        mid3 = pose.eyeball_centre(CORNEA) + rng.uniform(0, 6) * fwd + rng.normal(0, 0.7, 3) * [1, 1, 0]
        px_mm = intr.fx / L[2]
        mid = intr.project(mid3) + rng.normal(0, 1.0, 2) * px_mm
        r_px = CORNEA.limbus_radius * px_mm
        eye = EyeObservation("x", np.zeros(2), r_px, np.stack([mid - [30, 0], mid + [30, 0]]), np.zeros((16, 2)), unit(rot(5) @ fwd))
        ch = choose_branch(cands, eyeball_centre_image(eye, CORNEA, 3.0), intr, CORNEA, r_px / CORNEA.limbus_radius)
        return ch["branch"] == truth, ch["p_correct"]

    r10 = np.array([trial(10.0) for _ in range(500)])
    kept = r10[:, 1] >= 0.8
    rmix = np.array([trial(rng.uniform(2, 25)) for _ in range(1500)])
    hi = rmix[:, 1] >= 0.9
    check("tilt-sign cue (simulated landmarks)", r10[:, 0].mean() > 0.9 and r10[kept, 0].mean() > 0.97 and rmix[hi, 0].mean() > 0.95,
          f"10 deg tilt: {100 * r10[:, 0].mean():.1f} % right overall, {100 * r10[kept, 0].mean():.1f} % of the {100 * kept.mean():.0f} % kept at p >= 0.8; "
          f"tilt 2-25 deg, p >= 0.9: {100 * rmix[hi, 0].mean():.1f} % right")


N_RIM = 24


def test_rim_reflection() -> None:
    """A bright reflection that reaches the rim (EyeNeRF DSC00188) hides the limbus step there, and its
    inner edge fakes one at ~0.8 r. The photo parameters must reject it (brighter than the sclera, and
    the first circle stays within 10 % of the MediaPipe radius)."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi

    H, W, ss, a = 500, 800, 2, 90.0
    yy, xx = np.mgrid[0:H * ss, 0:W * ss]
    u, v = (xx + 0.5) / ss, (yy + 0.5) / ss
    errs, n_bad_old = [], 0
    for k in range(N_RIM):
        e_true = np.array([400 + rng.uniform(-4, 4), 250 + rng.uniform(-4, 4), a, a * np.cos(np.radians(rng.uniform(0, 15))), rng.uniform(-0.4, 0.4)])
        cx, cy = e_true[:2]
        half_w = 2.4 * a
        t = np.clip((u - cx) / half_w, -1, 1)
        up, lo = cy - a * (1 - t**2) + 0.1 * a, cy + 0.9 * a * (1 - t**2) - 0.05 * a
        ins = ellipse_signed_value(e_true, u, v) < 0
        val = np.where(ins, 0.30 + 0.05 * np.sin(np.arctan2(v - cy, u - cx) * 31), 0.82 - 0.08 * np.abs(t))
        val = np.where(np.hypot(u - cx, v - cy) < 0.33 * a, 0.06, val)
        a0 = rng.uniform(0, 2 * np.pi)
        rim = ins & (np.abs(np.angle(np.exp(1j * (np.arctan2(v - cy, u - cx) - a0)))) < np.radians(70)) & (np.hypot(u - cx, v - cy) > 0.78 * a)
        val = np.where(rim, 0.93, val)
        val = np.where((v < up) | (v > lo) | (np.abs(u - cx) > half_w), 0.72, val)
        img = np.clip(val.reshape(H, ss, W, ss).mean((1, 3)) + rng.normal(0, 0.01, (H, W)), 0, 1)
        img = np.repeat(img[..., None], 3, -1) * np.array([1.0, 0.92, 0.86])
        q = np.linspace(-1, 1, 9)
        poly = [(cx + z * half_w, cy - a * (1 - z**2) + 0.1 * a) for z in q] + [(cx + z * half_w, cy + 0.9 * a * (1 - z**2) - 0.05 * a) for z in q[::-1][1:-1]]
        m = Image.new("1", (W, H), 0)
        ImageDraw.Draw(m).polygon([(x - 0.5, y - 0.5) for x, y in poly], fill=1)
        aperture = ndi.distance_transform_edt(np.asarray(m, bool)) > 0.06 * a
        coarse = (cx + rng.normal(0, 8), cy + rng.normal(0, 8), a * rng.uniform(0.98, 1.05))
        prm = photo_edge_params(img, coarse, aperture)
        fit = refine_limbus(img, coarse, prm, "", aperture)
        errs.append(np.hypot(*(fit.ellipse[:2] - e_true[:2])) + abs(fit.ellipse[2] - e_true[2]))
        prm.white_max, prm.radius_tol = 2.0, None  # the previous behaviour
        try:
            g = refine_limbus(img, coarse, prm, "", aperture).ellipse
            n_bad_old += (np.hypot(*(g[:2] - e_true[:2])) + abs(g[2] - e_true[2])) > 2
        except RuntimeError:
            n_bad_old += 1
    errs = np.array(errs)
    check("limbus with a reflection at the rim", (errs > 2).sum() <= N_RIM // 6 and (errs > 2).sum() < n_bad_old,
          f"{N_RIM} eyes: {(errs > 2).sum()} fits > 2 px off (centre + radius), median {np.median(errs):.2f} px; without the fix {n_bad_old}")


def test_joint_branch() -> None:
    """Panorama mode is run with the iris subtraction here (this bright, patterned iris under a 30 %
    reflection needs it; the real capture_1 needs it off, see --remove-iris).
    Simulated capture: static textured room, the eye moving and tilting 6-14 deg over 5 frames, each
    cornea image rendered by exact reflection over a strong iris texture (reflection only 30 % of the
    brightness), ellipses perturbed by 0.3 px. The joint choice must recover every frame's branch."""
    intr = Intrinsics.from_focal(26000, 2400, 1600)
    from scipy import ndimage as ndi

    def capture(seed: int, n: int = 5):
        r = np.random.default_rng(seed)
        half = np.array([r.uniform(1800, 2600), r.uniform(1200, 1600), r.uniform(2500, 3500)])
        K = r.normal(0, 1, (12, 3)) / 300
        ph, col = r.uniform(0, 2 * np.pi, 12), r.uniform(0, 1, (12, 3))
        blobs, bcol = r.uniform(-1, 1, (10, 3)) * half, r.uniform(0, 1, (10, 3))

        def colour(X):
            c = 0.5 + 0.12 * np.sum(np.sin(X @ K.T + ph)[..., None] * (col - 0.5)[None], 1)
            for b, bc in zip(blobs, bcol):
                m = np.exp(-np.sum((X - b) ** 2, 1) / (2 * 300.0**2))[:, None]
                c = c * (1 - m) + m * bc
            return np.clip(c, 0, 1)

        frames, truth = [], []
        for k in range(n):
            L = np.array([r.uniform(-60, 60), r.uniform(-40, 40), r.uniform(1450, 1700)])
            los = unit(-L)
            a1 = unit(np.cross(los, [0, 1.0, 0]))
            a2 = np.cross(los, a1)
            tilt, az = np.radians(r.uniform(6, 14)), r.uniform(0, 2 * np.pi)
            g = np.cos(tilt) * los + np.sin(tilt) * (np.cos(az) * a1 + np.sin(az) * a2)
            pose = EyePose.from_limbus(L, g, CORNEA)
            e = project_circle(L, g, CORNEA.limbus_radius, intr)
            img = np.full((intr.height, intr.width, 3), 0.8)
            rr = int(e[2]) + 3
            ii, jj = np.mgrid[int(e[1]) - rr : int(e[1]) + rr + 1, int(e[0]) - rr : int(e[0]) + rr + 1]
            uu, vv = jj.ravel() + 0.5, ii.ravel() + 0.5
            ins = ellipse_signed_value(e, uu, vv) < 0
            w, X, ok = reflected_directions(pose, intr, CORNEA, uu[ins], vv[ins])
            t = np.min(np.where(w[ok] != 0, (np.sign(w[ok]) * half - X[ok]) / np.where(w[ok] != 0, w[ok], 1), np.inf), 1)
            du, dv = uu[ins][ok] - e[0], vv[ins][ok] - e[1]
            iris = 0.35 + 0.12 * np.sin(np.arctan2(dv, du) * 37) * np.cos(np.hypot(du, dv) / 4)
            iris = np.where(np.hypot(du, dv) < 0.35 * e[2], 0.05, iris)
            c = np.full((ins.sum(), 3), 0.3)
            c[ok] = 0.3 * colour(X[ok] + t[:, None] * w[ok]) + 0.7 * iris[:, None] * np.array([0.9, 0.6, 0.4])
            img[ii.ravel()[ins], jj.ravel()[ins]] = c
            img = np.clip(img + r.normal(0, 0.01, img.shape), 0, 1)
            e_fit = e + np.r_[r.normal(0, 0.3, 4), r.normal(0, 0.02)]
            cands = pose_candidates(e_fit, intr, CORNEA)
            truth.append(int(np.linalg.norm(cands["b1"].gaze - g) < np.linalg.norm(cands["b0"].gaze - g)))
            frames.append(Frame(f"f{k}", np.stack([ndi.gaussian_filter(img[..., q], 1.5) for q in range(3)], -1), e_fit, cands))
        return frames, np.array(truth)

    right = right_p = tot = 0
    margins = []
    for seed in (100, 101):
        frames, truth = capture(seed)
        remove_iris(frames)
        lab_p, _, _ = choose(panorama_scores(frames, intr, CORNEA))
        right_p += int((lab_p == truth).sum())
        lab, _, m = choose(pair_scores(frames, intr, CORNEA, None))
        right += int((lab == truth).sum())
        tot += len(truth)
        margins.append(m[-1]["flip_all"])
    check("joint branch choice (simulated captures)", right == tot and right_p == tot,
          f"{right}/{tot} (pixels) and {right_p}/{tot} (panorama) frames right over 2 captures (iris-dominated, reflection 30 %), "
          f"pixel flip-all margin {min(margins):.2f}")


if __name__ == "__main__":
    t0 = time.time()
    for test in [test_eyenerf_parity, test_unprojection, test_sphere_and_apex, test_inverse_of_forward, test_direction_colour_round_trip, test_limbus_fit,
                 test_limbus_under_eyelids, test_tilt_sign_cue, test_rim_reflection, test_joint_branch]:
        try:
            test()
        except Exception as ex:  # report and continue
            check(test.__name__, False, f"{type(ex).__name__}: {ex}")
    n_fail = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed in {time.time() - t0:.1f}s")
    sys.exit(1 if n_fail else 0)
