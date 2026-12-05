"""Find the limbus (the cornea/sclera boundary) in a photo and fit it as an ellipse to sub-pixel accuracy.

Pipeline (validated on data/synth_mirror):
  1. locate_eye_region: coarse circle from the largest dark blob inside the bright surround.
  2. refine_limbus:
     a. 720 radial profiles from the coarse centre; on each, the outermost dark->bright step that
        enters the white sclera and is not clipped on the inside; circle RANSAC on those points;
     b. profiles again, in a narrow band around that circle, taking the strongest qualifying step;
        ellipse RANSAC (Sampson distance) and a robust least-squares polish.

The "white outside / not clipped inside" tests assume a bright sclera, as in the renders. They are
parameters (EdgeParams) so real photos can relax them later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

from geometry import conic_to_ellipse, normalise_ellipse


def to_float_rgb(img: np.ndarray) -> np.ndarray:
    """uint8 / uint16 / float image -> float64 RGB in [0, 1]."""
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, -1)
    img = img[..., :3]
    if img.dtype == np.uint8:
        return img.astype(np.float64) / 255.0
    if img.dtype == np.uint16:
        return img.astype(np.float64) / 65535.0
    return np.clip(img.astype(np.float64), 0, 1)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


# --------------------------------------------------------------------------- coarse location


def locate_eye_region(img: np.ndarray) -> tuple[float, float, float]:
    """Coarse (cx, cy, r) of the cornea for images without a face.

    The cornea (or iris) is the largest region darker than its bright surround: Otsu threshold on
    the min-channel inside the rendered (non-black) area, cleaned up, holes filled.
    """
    from skimage.filters import threshold_otsu

    mn = img.min(-1)
    win = img.mean(-1) > 0.02
    th = threshold_otsu(mn[win])
    cand = (mn < th) & win
    cand = ndi.binary_opening(cand, iterations=2)
    cand = ndi.binary_closing(cand, structure=np.ones((3, 3)), iterations=6)
    cand = ndi.binary_fill_holes(cand)
    lab, n = ndi.label(cand)
    if n == 0:
        raise RuntimeError("no dark region found; pass --roi cx,cy,r")
    k = 1 + int(np.argmax(ndi.sum(cand, lab, range(1, n + 1))))
    ys, xs = np.nonzero(lab == k)
    return float(xs.mean() + 0.5), float(ys.mean() + 0.5), float(np.sqrt(len(xs) / np.pi))


# --------------------------------------------------------------------------- conic fitting


def fit_conic(xy: np.ndarray) -> np.ndarray:
    """Algebraic least-squares conic through points (Hartley-normalised SVD); returns a 3x3 conic."""
    m = xy.mean(0)
    sc = np.sqrt(2) / np.sqrt(((xy - m) ** 2).sum(1)).mean()
    X, Y = ((xy - m) * sc).T
    q = np.linalg.svd(np.stack([X * X, X * Y, Y * Y, X, Y, np.ones_like(X)], 1), full_matrices=False)[2][-1]
    Cn = np.array([[q[0], q[1] / 2, q[3] / 2], [q[1] / 2, q[2], q[4] / 2], [q[3] / 2, q[4] / 2, q[5]]])
    T = np.array([[sc, 0, -sc * m[0]], [0, sc, -sc * m[1]], [0, 0, 1]])
    C = T.T @ Cn @ T
    return C / np.linalg.norm(C)


def is_ellipse(C: np.ndarray) -> bool:
    return C[0, 0] * C[1, 1] - C[0, 1] ** 2 > 0


def sampson(C: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """First-order geometric distance of points to a conic (pixels)."""
    P = np.c_[xy, np.ones(len(xy))]
    val = np.einsum("ni,ij,nj->n", P, C, P)
    return val / np.linalg.norm(2 * (P @ C)[:, :2], axis=1)


def ransac_circle(xy, rng, thr=1.5, iters=400, r_range=None):
    """r_range: optional (lo, hi) that a hypothesis' radius must lie in."""
    best = None
    for _ in range(iters):
        p = xy[rng.choice(len(xy), 3, replace=False)]
        try:
            cx, cy, k = np.linalg.solve(np.c_[2 * p, np.ones(3)], (p**2).sum(1))
        except np.linalg.LinAlgError:
            continue
        r = np.sqrt(max(k + cx * cx + cy * cy, 0.0))
        if r_range is not None and not (r_range[0] <= r <= r_range[1]):
            continue
        inl = np.abs(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - r) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 3:
        raise RuntimeError("no circle of plausible radius fits the limbus edge points")
    p = xy[best]
    sol = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p**2).sum(1), rcond=None)[0]
    centre = sol[:2]
    r = np.sqrt(sol[2] + centre @ centre)
    return centre, float(r), np.abs(np.hypot(xy[:, 0] - centre[0], xy[:, 1] - centre[1]) - r) < thr


def ransac_ellipse(xy, rng, thr=0.5, iters=600):
    best = None
    for _ in range(iters):
        C = fit_conic(xy[rng.choice(len(xy), 6, replace=False)])
        if not is_ellipse(C):
            continue
        inl = np.abs(sampson(C, xy)) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    C = fit_conic(xy[best])
    inl = np.abs(sampson(C, xy)) < thr
    return fit_conic(xy[inl]), inl


def polish_ellipse(e: np.ndarray, xy: np.ndarray, f_scale: float = 0.2) -> np.ndarray:
    """Robust (soft-L1) least squares on Sampson distances. Parametrised by the centre and the
    quadratic form (A, B, C) of (x-x0)^T [[A,B],[B,C]] (x-x0) = 1, which stays regular when a = b."""
    cx, cy, a, b, th = e
    c, s = np.cos(th), np.sin(th)
    A = c * c / a**2 + s * s / b**2
    B = c * s * (1 / a**2 - 1 / b**2)
    Cq = s * s / a**2 + c * c / b**2
    scale = a * a  # keep the parameters O(1)

    def resid(prm):
        x0, y0, A_, B_, C_ = prm[0], prm[1], prm[2] / scale, prm[3] / scale, prm[4] / scale
        dx, dy = xy[:, 0] - x0, xy[:, 1] - y0
        f = A_ * dx * dx + 2 * B_ * dx * dy + C_ * dy * dy - 1
        gx, gy = 2 * (A_ * dx + B_ * dy), 2 * (B_ * dx + C_ * dy)
        return f / np.hypot(gx, gy)

    sol = least_squares(resid, [cx, cy, A * scale, B * scale, Cq * scale], loss="soft_l1", f_scale=f_scale).x
    x0, y0 = sol[:2]
    M2 = np.array([[sol[2], sol[3]], [sol[3], sol[4]]]) / scale
    lam, vec = np.linalg.eigh(M2)
    return normalise_ellipse([x0, y0, 1 / np.sqrt(lam[0]), 1 / np.sqrt(lam[1]), np.arctan2(vec[1, 0], vec[0, 0])])


# --------------------------------------------------------------------------- edge detection


@dataclass
class EdgeParams:
    rays: int = 720
    step: float = 0.25  # sampling step along each ray (px)
    smooth_sigma: float = 1.0
    feature: str = "lum"  # "lum" (sRGB luminance) or "min_linear" (linear min-channel)
    order: int = 3  # interpolation order for the profiles (cubic avoids pixel locking)
    min_slope: float = 0.02  # minimum step slope per pixel (on the feature)
    white_level: float = 0.97  # min-channel just outside must exceed this (bright sclera)
    white_max: float = 2.0  # ... and stay below this (photos: brighter than sclera = a reflection, not sclera)
    clipped_level: float = 0.95  # min-channel just inside must stay below this (skip clipped arcs)
    outside_px: tuple = (1.0, 4.0)
    inside_px: tuple = (1.5, 4.0)
    first_band: tuple = (0.7, 1.6)  # x coarse radius
    second_band_px: float = 5.0
    circle_thr: float = 1.5
    ellipse_thr: float = 0.5
    polish: bool = True
    radius_tol: float | None = None  # first circle must be within this fraction of the coarse radius
    seed: int = 0


@dataclass
class LimbusFit:
    ellipse: np.ndarray  # (cx, cy, a, b, theta)
    points: np.ndarray  # edge points of the final pass (N, 2)
    inliers: np.ndarray  # (N,) bool
    rms: float  # RMS Sampson distance of the inliers (px)
    coarse: tuple = ()
    circle: tuple = ()
    method: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def inlier_ratio(self) -> float:
        return float(self.inliers.mean()) if len(self.inliers) else 0.0

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "ellipse_cx_cy_a_b_theta": [float(v) for v in self.ellipse],
            "edge_points": int(len(self.points)),
            "inlier_ratio": self.inlier_ratio,
            "rms_px": self.rms,
            "coarse_cx_cy_r": [float(v) for v in self.coarse],
            "circle_cx_cy_r": [float(v) for v in self.circle],
            **self.extra,
        }


def _feature_images(img: np.ndarray, prm: EdgeParams):
    if prm.feature == "lum":
        feat = img.mean(-1)
    elif prm.feature == "min_linear":
        feat = srgb_to_linear(img.min(-1))
    else:
        raise ValueError(prm.feature)
    return ndi.gaussian_filter(feat, prm.smooth_sigma), ndi.gaussian_filter(img.min(-1), prm.smooth_sigma)


def radial_edges(feat, white, centre, r_lo, r_hi, prm: EdgeParams, mode: str) -> np.ndarray:
    """Sub-pixel limbus candidates along rays from `centre`.

    mode "outer": the outermost qualifying dark->bright step; "max": the strongest one.
    A step qualifies if its slope exceeds min_slope, the min-channel just outside is white
    (sclera) and the min-channel just inside is not clipped.
    """
    ang = np.linspace(0, 2 * np.pi, prm.rays, endpoint=False)
    rho = np.arange(r_lo, r_hi, prm.step)
    X = centre[0] + np.outer(np.cos(ang), rho)
    Y = centre[1] + np.outer(np.sin(ang), rho)
    coords = [Y - 0.5, X - 0.5]
    prof = ndi.map_coordinates(feat, coords, order=prm.order, mode="nearest")
    wh = ndi.map_coordinates(white, coords, order=1, mode="nearest")
    der = np.gradient(prof, axis=1) / prm.step
    o0, o1 = int(prm.outside_px[0] / prm.step), int(prm.outside_px[1] / prm.step)
    i0, i1 = int(prm.inside_px[0] / prm.step), int(prm.inside_px[1] / prm.step)
    n = len(rho)
    pts = []
    for k in range(len(ang)):
        dd = der[k]
        pk = np.nonzero((dd[1:-1] > dd[:-2]) & (dd[1:-1] >= dd[2:]) & (dd[1:-1] > prm.min_slope))[0] + 1
        pk = [j for j in pk if j - i1 >= 0 and j + o1 < n and prm.white_level < wh[k, j + o0 : j + o1].mean() < prm.white_max and wh[k, j - i1 : j - i0].mean() < prm.clipped_level]
        if not pk:
            continue
        j = pk[-1] if mode == "outer" else pk[int(np.argmax(dd[pk]))]
        den = dd[j - 1] - 2 * dd[j] + dd[j + 1]
        off = 0.5 * (dd[j - 1] - dd[j + 1]) / den if den < 0 else 0.0
        r = rho[j] + np.clip(off, -1, 1) * prm.step
        pts.append([centre[0] + r * np.cos(ang[k]), centre[1] + r * np.sin(ang[k])])
    return np.array(pts).reshape(-1, 2)


def _in_mask(mask: np.ndarray | None, xy: np.ndarray) -> np.ndarray:
    if mask is None or not len(xy):
        return np.ones(len(xy), bool)
    j = np.clip(np.floor(xy[:, 0]).astype(int), 0, mask.shape[1] - 1)
    i = np.clip(np.floor(xy[:, 1]).astype(int), 0, mask.shape[0] - 1)
    return mask[i, j]


# Below this fraction of the limbus visible, the ellipse is poorly determined: on synthetic eyes with
# lids and a rim-touching reflection, 68 % of fits under 0.25 coverage were > 2 px off, 24 % at
# 0.25-0.30, 11 % at 0.30-0.35 and 3 % above (EyeNeRF DSC00188, which failed, had 0.22).
RELIABLE_COVERAGE = 0.30


def angular_coverage(xy: np.ndarray, centre, bins: int = 72) -> float:
    """Fraction of directions around `centre` that contain at least one edge point."""
    if not len(xy):
        return 0.0
    ang = np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0])
    return float(len(np.unique(np.floor((ang + np.pi) / (2 * np.pi) * bins).astype(int) % bins)) / bins)


def photo_edge_params(img: np.ndarray, coarse: tuple[float, float, float], aperture: np.ndarray | None) -> EdgeParams:
    """EdgeParams for real photos: the sclera test is relative to this eye's own sclera brightness
    (median min-channel inside the eye opening, outside 1.2x the iris): 0.75-1.15x of it instead of
    > 0.97, only truly
    saturated arcs count as clipped, and the first search band is narrower because the iris
    landmarks already give the radius to ~10 %."""
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(xx + 0.5 - coarse[0], yy + 0.5 - coarse[1])
    sel = (r > 1.2 * coarse[2]) & (r < 3.0 * coarse[2])
    if aperture is not None:
        sel &= aperture
    mn = img.min(-1)
    sclera = float(np.median(mn[sel])) if sel.sum() >= 30 else None
    white, white_max = (0.75 * sclera, 1.15 * sclera) if sclera else (0.0, 2.0)
    # radius_tol: MediaPipe's iris radius was within 3 % of the fitted limbus on the EyeNeRF captures
    # white_max: a reflection that reaches the rim (a window, a lamp) is brighter than the sclera; its
    # inner edge would otherwise pass as a limbus step at ~0.8 r (seen on EyeNeRF DSC00188)
    return EdgeParams(white_level=white, white_max=white_max, clipped_level=0.985, first_band=(0.75, 1.35), radius_tol=0.10)


def refine_limbus(img: np.ndarray, coarse: tuple[float, float, float], prm: EdgeParams | None = None, method: str = "",
                  aperture: np.ndarray | None = None) -> LimbusFit:
    """aperture: optional boolean mask of the visible eye opening; edge points outside it (eyelids,
    lashes) are discarded before every fit."""
    prm = prm or EdgeParams()
    rng = np.random.default_rng(prm.seed)
    feat, white = _feature_images(img, prm)
    c0 = np.array(coarse[:2], dtype=np.float64)
    r0 = float(coarse[2])
    p1 = radial_edges(feat, white, c0, prm.first_band[0] * r0, prm.first_band[1] * r0, prm, "outer")
    p1 = p1[_in_mask(aperture, p1)]
    if len(p1) < 20:
        raise RuntimeError(f"too few limbus edge points ({len(p1)}) around the coarse circle")
    r_range = (r0 * (1 - prm.radius_tol), r0 * (1 + prm.radius_tol)) if prm.radius_tol else None
    cc, rc, _ = ransac_circle(p1, rng, prm.circle_thr, r_range=r_range)
    p2 = radial_edges(feat, white, cc, rc - prm.second_band_px, rc + prm.second_band_px, prm, "max")
    p2 = p2[_in_mask(aperture, p2)]
    if len(p2) < 20:
        raise RuntimeError(f"too few limbus edge points ({len(p2)}) in the refinement band")
    C, inl = ransac_ellipse(p2, rng, prm.ellipse_thr)
    e = conic_to_ellipse(C)
    if prm.polish:
        e = polish_ellipse(e, p2[inl])
    from geometry import ellipse_to_conic

    d = sampson(ellipse_to_conic(e), p2)
    inl = np.abs(d) < prm.ellipse_thr
    extra = {"angular_coverage": angular_coverage(p2[inl], e[:2])} if aperture is not None else {}
    return LimbusFit(e, p2, inl, float(np.sqrt(np.mean(d[inl] ** 2))), tuple(coarse), (cc[0], cc[1], rc), method, extra)


def mask_ellipse(mask: np.ndarray) -> np.ndarray:
    """Ellipse through the boundary of a binary mask: midpoints between inside/outside 4-neighbours."""
    m = mask.astype(bool)
    pts = []
    iy, ix = np.nonzero(m[:, :-1] != m[:, 1:])  # horizontal transitions between (i, j) and (i, j + 1)
    pts.append(np.stack([ix + 1.0, iy + 0.5], 1))
    iy, ix = np.nonzero(m[:-1, :] != m[1:, :])
    pts.append(np.stack([ix + 0.5, iy + 1.0], 1))
    xy = np.concatenate(pts)
    e = conic_to_ellipse(fit_conic(xy))
    return polish_ellipse(e, xy, f_scale=1.0)
