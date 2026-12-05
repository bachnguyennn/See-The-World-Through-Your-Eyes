"""Cornea geometry for single-image corneal-reflection flattening.

Conventions (kept identical to eyenerf/eyenerf/eyenerf_datamanager.py and eyenerf_dataparser.py):

* Units are millimetres. The camera frame is OpenCV: x right, y down, z forward.
* Pixel index (row i, col j) has continuous image coordinates (u, v) = (j + 0.5, i + 0.5),
  and u = fx * x / z + cx with cx = W / 2, cy = H / 2, fy = fx (eyenerf_dataparser.py L146-167).
* Cornea local frame: origin at the apex, +z pointing into the eye. The front surface is the
  ellipsoid x^2 + y^2 + p z^2 - 2 R z = 0 with p = 1 - e^2, for 0 <= z < t_b (cap height).
  Outward normal = normalised gradient (x, y, p z - R). Reflection r = d - 2 (d.n) n.
* A pose is the apex A (camera frame, mm) plus the outward unit gaze g. Local coordinates are
  R^T (X - A), where R is any rotation whose third column is -g (the cornea is rotationally
  symmetric, so roll about the axis does not matter).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# --------------------------------------------------------------------------- camera


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @classmethod
    def from_transforms(cls, path: str | Path) -> "Intrinsics":
        """Read a nerfstudio transforms json the way eyenerf_dataparser.py does (fy = fx, centred)."""
        meta = json.loads(Path(path).read_text())
        fx = float(meta["fl_x"])
        w, h = int(meta["image_width"]), int(meta["image_height"])
        return cls(fx, fx, w / 2.0, h / 2.0, w, h)

    @classmethod
    def from_focal(cls, fx: float, width: int, height: int) -> "Intrinsics":
        return cls(fx, fx, width / 2.0, height / 2.0, width, height)

    def rays(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Unit ray directions (N, 3) through continuous pixel coordinates."""
        d = np.stack([(u - self.cx) / self.fx, (v - self.cy) / self.fy, np.ones_like(u, dtype=np.float64)], -1)
        return unit(d)

    def project(self, X: np.ndarray) -> np.ndarray:
        """Camera-frame points (..., 3) -> continuous pixel coordinates (..., 2)."""
        return np.stack([self.fx * X[..., 0] / X[..., 2] + self.cx, self.fy * X[..., 1] / X[..., 2] + self.cy], -1)


# --------------------------------------------------------------------------- cornea


@dataclass(frozen=True)
class CorneaModel:
    R: float = 7.8  # radius of curvature at the apex (mm)
    e: float = 0.5  # eccentricity
    t_b: float = 2.18  # cap height: the limbus plane is at local z = t_b (mm)
    eyeball_radius: float = 12.0  # mm, only used to report the eyeball centre

    @property
    def p(self) -> float:
        return 1.0 - self.e**2

    @property
    def limbus_radius(self) -> float:
        """Radius of the cap's rim, r_L^2 = 2 R t_b - p t_b^2 (5.5176 mm for the defaults)."""
        return float(np.sqrt(2 * self.R * self.t_b - self.p * self.t_b**2))

    @property
    def limbus_to_eyeball_centre(self) -> float:
        return float(np.sqrt(self.eyeball_radius**2 - self.limbus_radius**2))

    @classmethod
    def from_scene_info(cls, path: str | Path) -> "CorneaModel":
        cm = json.loads(Path(path).read_text())["cornea_model_m"]
        return cls(
            R=cm["R_apex"] * 1e3,
            e=cm["eccentricity"],
            t_b=cm["height"] * 1e3,
            eyeball_radius=cm.get("eyeball_radius", 0.012) * 1e3,
        )


def ray_cornea_intersect(o: np.ndarray, d: np.ndarray, cornea: CorneaModel):
    """Port of eyenerf batched_ray_ellipse_intersection (datamanager L94-125), in the local frame.

    Takes the near root and keeps hits with disc > 0 and z < t_b, exactly like eyenerf, but returns
    full-size arrays plus a validity mask instead of compacting them.
    """
    o = np.broadcast_to(np.asarray(o, dtype=np.float64), d.shape)
    p, R = cornea.p, cornea.R
    a = d[:, 0] ** 2 + d[:, 1] ** 2 + p * d[:, 2] ** 2
    b = 2 * (o[:, 0] * d[:, 0] + o[:, 1] * d[:, 1] + p * o[:, 2] * d[:, 2] - R * d[:, 2])
    c = o[:, 0] ** 2 + o[:, 1] ** 2 + p * o[:, 2] ** 2 - 2 * R * o[:, 2]
    disc = b * b - 4 * a * c
    t = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2 * a)
    X = o + t[:, None] * d
    valid = (disc > 0) & (X[:, 2] < cornea.t_b)
    return X, t, valid


def cornea_normals(X: np.ndarray, cornea: CorneaModel) -> np.ndarray:
    """Port of eyenerf compute_cornea_normals (datamanager L57-67): outward unit normals."""
    return unit(np.stack([X[:, 0], X[:, 1], cornea.p * X[:, 2] - cornea.R], -1))


def point_with_normal(n: np.ndarray, cornea: CorneaModel) -> np.ndarray:
    """The surface point whose outward normal is n (local frame). Needs n_z < 0 to be on the front."""
    p, R = cornea.p, cornea.R
    t = R / np.sqrt(p * (n[:, 0] ** 2 + n[:, 1] ** 2) + n[:, 2] ** 2)
    return np.stack([t * n[:, 0], t * n[:, 1], (R + t * n[:, 2]) / p], -1)


def reflect(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    return d - 2 * np.sum(d * n, -1, keepdims=True) * n


# --------------------------------------------------------------------------- pose


@dataclass
class EyePose:
    apex: np.ndarray  # (3,) camera frame, mm
    gaze: np.ndarray  # (3,) outward unit gaze (points away from the eyeball, roughly at the camera)
    label: str = ""

    def __post_init__(self):
        self.apex = np.asarray(self.apex, dtype=np.float64)
        self.gaze = unit(self.gaze)

    def rotation(self) -> np.ndarray:
        """Local -> camera rotation; third column is -gaze (local +z points into the eye)."""
        z = -self.gaze
        helper = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x = unit(np.cross(helper, z))
        y = np.cross(z, x)
        return np.stack([x, y, z], 1)

    def limbus_centre(self, cornea: CorneaModel) -> np.ndarray:
        return self.apex - cornea.t_b * self.gaze

    def eyeball_centre(self, cornea: CorneaModel) -> np.ndarray:
        return self.limbus_centre(cornea) - cornea.limbus_to_eyeball_centre * self.gaze

    @classmethod
    def from_limbus(cls, centre: np.ndarray, gaze: np.ndarray, cornea: CorneaModel, label: str = "") -> "EyePose":
        g = unit(gaze)
        return cls(np.asarray(centre, dtype=np.float64) + cornea.t_b * g, g, label)

    def to_dict(self, cornea: CorneaModel) -> dict:
        L = self.limbus_centre(cornea)
        los = unit(-L)  # direction from the limbus centre towards the camera
        return {
            "label": self.label,
            "apex_mm": self.apex.tolist(),
            "limbus_centre_mm": L.tolist(),
            "eyeball_centre_mm": self.eyeball_centre(cornea).tolist(),
            "gaze": self.gaze.tolist(),
            "distance_mm": float(np.linalg.norm(L)),
            "tilt_from_line_of_sight_deg": float(np.degrees(np.arccos(np.clip(self.gaze @ los, -1, 1)))),
        }


def reflected_directions(pose: EyePose, intr: Intrinsics, cornea: CorneaModel, u: np.ndarray, v: np.ndarray):
    """Forward map: pixel -> reflected world direction (camera frame).

    Returns (r_cam (N, 3), hit point in camera frame (N, 3), valid (N,)).
    """
    R = pose.rotation()
    d = intr.rays(np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64))
    o_local = R.T @ (-pose.apex)
    d_local = d @ R  # rows: R^T d
    X, _, valid = ray_cornea_intersect(o_local, d_local, cornea)
    n = cornea_normals(X, cornea)
    r_local = reflect(d_local, n)
    return r_local @ R.T, X @ R.T + pose.apex, valid


def inverse_map(pose: EyePose, intr: Intrinsics, cornea: CorneaModel, w_cam: np.ndarray, n_iter: int = 6):
    """Exact inverse of the reflection map: world direction -> image point that reflects it.

    For a mirror, the surface normal bisects the reversed incident ray and the reflected ray:
    n ~ w - d. Iterate d <- unit(X - o), n <- unit(w - d), X <- point_with_normal(n). The camera is
    ~70 cornea radii away, so each step shrinks the error ~100x.

    Returns (uv (N, 2) continuous pixel coords, valid (N,)). Valid means the solution lies on the
    cap (0 <= z < t_b), faces the camera and satisfies the reflection law.
    """
    R = pose.rotation()
    o = R.T @ (-pose.apex)
    w = unit(w_cam) @ R
    X = np.zeros_like(w)
    for _ in range(n_iter):
        d = unit(X - o)
        n = unit(w - d)
        X = point_with_normal(n, cornea)
    d = unit(X - o)
    n_surf = cornea_normals(X, cornea)
    resid = np.linalg.norm(reflect(d, n_surf) - w, axis=-1)
    valid = (n[:, 2] < 0) & (X[:, 2] >= 0) & (X[:, 2] < cornea.t_b) & (np.sum(d * n_surf, -1) < 0) & (resid < 1e-6)
    return intr.project(X @ R.T + pose.apex), valid


# --------------------------------------------------------------------------- ellipses and conics
# Ellipse parameters: (cx, cy, a, b, theta) in continuous pixels, a >= b, theta = angle of the
# a-axis from +x towards +y (image y points down).


def normalise_ellipse(e) -> np.ndarray:
    cx, cy, a, b, th = map(float, e)
    a, b = abs(a), abs(b)
    if b > a:
        a, b, th = b, a, th + np.pi / 2
    th = (th + np.pi / 2) % np.pi - np.pi / 2
    return np.array([cx, cy, a, b, th])


def ellipse_to_conic(e) -> np.ndarray:
    cx, cy, a, b, th = map(float, e)
    c, s = np.cos(th), np.sin(th)
    A = c * c / a**2 + s * s / b**2
    B = 2 * c * s * (1 / a**2 - 1 / b**2)
    C = s * s / a**2 + c * c / b**2
    D = -2 * A * cx - B * cy
    E = -B * cx - 2 * C * cy
    F = A * cx * cx + B * cx * cy + C * cy * cy - 1
    Q = np.array([[A, B / 2, D / 2], [B / 2, C, E / 2], [D / 2, E / 2, F]])
    return Q / np.linalg.norm(Q)


def conic_to_ellipse(Q: np.ndarray) -> np.ndarray:
    Q = np.asarray(Q, dtype=np.float64)
    if Q[0, 0] + Q[1, 1] < 0:
        Q = -Q
    M2 = Q[:2, :2]
    centre = np.linalg.solve(M2, -Q[:2, 2])
    f0 = Q[2, 2] + Q[:2, 2] @ centre  # conic value at the centre
    lam, vec = np.linalg.eigh(M2)  # ascending; the major axis has the smaller eigenvalue
    if not (lam[0] > 0 and f0 < 0):
        raise ValueError("conic is not a real ellipse")
    a, b = np.sqrt(-f0 / lam[0]), np.sqrt(-f0 / lam[1])
    th = np.arctan2(vec[1, 0], vec[0, 0])
    return normalise_ellipse([centre[0], centre[1], a, b, th])


def ellipse_signed_value(e, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(x'/a)^2 + (y'/b)^2 - 1 in the ellipse's own axes: < 0 inside."""
    cx, cy, a, b, th = map(float, e)
    c, s = np.cos(th), np.sin(th)
    xr = (u - cx) * c + (v - cy) * s
    yr = -(u - cx) * s + (v - cy) * c
    return (xr / a) ** 2 + (yr / b) ** 2 - 1


def shrink_ellipse(e, px: float) -> np.ndarray:
    cx, cy, a, b, th = map(float, e)
    return np.array([cx, cy, max(a - px, 1.0), max(b - px, 1.0), th])


def project_circle(centre: np.ndarray, normal: np.ndarray, radius: float, intr: Intrinsics) -> np.ndarray:
    """Exact image ellipse of a 3D circle (camera frame, mm)."""
    n = unit(normal)
    helper = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = unit(np.cross(n, helper))
    v = np.cross(n, u)
    Hm = intr.K @ np.stack([radius * u, radius * v, np.asarray(centre, dtype=np.float64)], 1)
    Hi = np.linalg.inv(Hm)
    return conic_to_ellipse(Hi.T @ np.diag([1.0, 1.0, -1.0]) @ Hi)


@dataclass
class CircleCandidate:
    centre: np.ndarray  # limbus centre, camera frame, mm
    normal: np.ndarray  # outward unit normal = gaze


def unproject_ellipse(e, radius: float, intr: Intrinsics) -> list[CircleCandidate]:
    """Closed-form 3D circle(s) of known radius whose image is the ellipse e.

    Back-project the ellipse to the cone Q = K^T C K, take its eigenvalues l1 >= l2 > 0 > l3 and
    eigenvectors V. The circular sections have normal V (+-alpha, 0, beta) and, for radius r,
    centre V r / sqrt(-l1 l3) (+-alpha l3, 0, beta l1), with one shared sign. Returns the two
    candidates with canonical labels: index 0 tilts towards the ellipse's minor-axis direction m
    (m chosen with m_y >= 0), index 1 away from it.
    """
    e = normalise_ellipse(e)
    Q = intr.K.T @ ellipse_to_conic(e) @ intr.K
    Q = (Q + Q.T) / 2
    Q /= np.linalg.norm(Q)
    if np.linalg.det(Q) > 0:
        Q = -Q
    lam, V = np.linalg.eigh(Q)
    order = np.argsort(-lam)
    lam, V = lam[order], V[:, order]
    l1, l2, l3 = lam
    alpha = np.sqrt(max((l1 - l2) / (l1 - l3), 0.0))
    beta = np.sqrt(max((l2 - l3) / (l1 - l3), 0.0))
    cands = []
    for s in (1.0, -1.0):
        n = V @ np.array([s * alpha, 0.0, beta])
        c = V @ (radius / np.sqrt(-l1 * l3) * np.array([s * alpha * l3, 0.0, beta * l1]))
        if c[2] < 0:
            c, n = -c, -n
        if n @ c > 0:
            n = -n
        cands.append(CircleCandidate(c, unit(n)))
    # canonical labels from the image-plane tilt direction
    m = np.array([-np.sin(e[4]), np.cos(e[4])])
    if m[1] < 0 or (m[1] == 0 and m[0] < 0):
        m = -m
    def tilt_score(cand: CircleCandidate) -> float:
        los = unit(cand.centre)
        t = cand.normal - (cand.normal @ los) * los
        return float(t[:2] @ m)
    cands.sort(key=tilt_score, reverse=True)
    return cands


def pose_candidates(e, intr: Intrinsics, cornea: CorneaModel, radius: float | None = None) -> dict[str, EyePose]:
    """Both ellipse branches plus the 'frontal' pose (gaze along the line of sight to the camera)."""
    r = cornea.limbus_radius if radius is None else radius
    c0, c1 = unproject_ellipse(e, r, intr)
    L_mid = 0.5 * (c0.centre + c1.centre)
    return {
        "b0": EyePose.from_limbus(c0.centre, c0.normal, cornea, "b0"),
        "b1": EyePose.from_limbus(c1.centre, c1.normal, cornea, "b1"),
        "frontal": EyePose.from_limbus(L_mid, -unit(L_mid), cornea, "frontal"),
    }


def weak_perspective(e, intr: Intrinsics, radius: float) -> dict:
    """The pasted proposal's formulas, kept as a cross-check: d = f r / a, tau = arccos(b / a)."""
    e = normalise_ellipse(e)
    return {
        "distance_mm": float(intr.fx * radius / e[2]),
        "tilt_deg": float(np.degrees(np.arccos(np.clip(e[3] / e[2], -1, 1)))),
        "tilt_axis_deg": float(np.degrees(e[4])),
    }


def eyenerf_init_pose(mask: np.ndarray, intr: Intrinsics, cornea: CorneaModel) -> EyePose:
    """EyeNeRF's initial pose for synthetic data (get_scene_data, datamanager L186-272).

    Centre from the integer midpoints of the mask edge's extents, radius = half the largest pairwise
    distance between edge pixels, depth = 5.518562874 * fx / r (puts the apex at the depth the limbus
    radius implies), rotation = identity (cornea axis parallel to the optical axis).
    """
    from scipy.ndimage import binary_dilation
    from scipy.spatial import ConvexHull

    m = mask.astype(bool)
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    edge = m & binary_dilation(~m, structure=cross)
    ys, xs = np.nonzero(edge)
    cx = int(xs.max()) + (int(xs.min()) - int(xs.max())) // 2
    cy = int(ys.max()) + (int(ys.min()) - int(ys.max())) // 2
    pts = np.stack([ys, xs], 1).astype(np.float64)
    hull = pts[ConvexHull(pts).vertices]
    radius = np.sqrt(((hull[:, None] - hull[None]) ** 2).sum(-1)).max() / 2
    depth = 5.518562874251497 * intr.fx / radius
    apex = np.array([(cx - intr.width / 2.0) * depth / intr.fx, (cy - intr.height / 2.0) * depth / intr.fy, depth])
    return EyePose(apex, np.array([0.0, 0.0, -1.0]), "eyenerf_init")
