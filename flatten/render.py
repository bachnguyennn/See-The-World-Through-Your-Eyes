"""Render flattened views and panoramas from a single corneal image.

For every output pixel we take its viewing direction w (camera frame), find with the exact inverse
reflection map the image point whose corneal reflection points along w, and sample the photo there.
Reflections are treated as if the scene were infinitely far away (directions only), so the views
ignore the few centimetres between the eye and any other viewpoint.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from geometry import CorneaModel, EyePose, Intrinsics, ellipse_signed_value, inverse_map, unit

# NeRF / world frame <-> OpenCV camera frame (eyenerf datamanager L661-690). M is its own inverse.
M_NERF_TO_CV = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
IMAGE_UP = np.array([0.0, -1.0, 0.0])  # "up" in the photo, in camera coordinates


@dataclass
class ViewSpec:
    name: str
    basis: np.ndarray  # columns: right, down, forward (camera frame); det = +1
    fx: float
    width: int
    height: int

    def directions(self) -> np.ndarray:
        """Unit directions (H*W, 3) through the output pixel centres."""
        j, i = np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)
        x = (j - self.width / 2) / self.fx
        y = (i - self.height / 2) / self.fx
        d = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3) @ self.basis.T
        return unit(d)


def _check_basis(basis: np.ndarray) -> np.ndarray:
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-6) or np.linalg.det(basis) < 0:
        raise ValueError("view basis must be a proper rotation (right, down, forward)")
    return basis


def make_view(name: str, forward, up_hint=IMAGE_UP, fov_deg: float = 70.0, width: int = 512, height: int = 512) -> ViewSpec:
    f = unit(forward)
    right = unit(np.cross(f, up_hint))
    up = np.cross(right, f)
    basis = _check_basis(np.stack([right, -up, f], 1))
    return ViewSpec(name, basis, (width / 2) / np.tan(np.radians(fov_deg) / 2), width, height)


def views_from_transforms(path: str | Path) -> list[ViewSpec]:
    """The test cameras of a nerfstudio transforms json (OpenGL c2w in the NeRF frame)."""
    meta = json.loads(Path(path).read_text())
    w, h = int(meta["image_width"]), int(meta["image_height"])
    views = []
    for fr in meta["frames"]:
        c2w = np.asarray(fr["transform_matrix"], dtype=np.float64)[:3, :3]
        right, up, back = (M_NERF_TO_CV @ c2w).T
        basis = _check_basis(np.stack([right, -up, -back], 1))
        views.append(ViewSpec(Path(fr["file_path"]).stem, basis, float(fr.get("fl_x", meta["fl_x"])), w, h))
    return views


def default_views(pose: EyePose, fov_deg: float = 70.0, res: int = 512) -> list[ViewSpec]:
    """'forward' looks from the eye back at the camera (where the reflection is centred);
    'gaze' looks along the estimated gaze. Both keep the photo's up direction."""
    return [
        make_view("view_forward", -pose.apex, IMAGE_UP, fov_deg, res, res),
        make_view("view_gaze", pose.gaze, IMAGE_UP, fov_deg, res, res),
    ]


def sample_image(img: np.ndarray, uv: np.ndarray, order: int = 1) -> np.ndarray:
    """Sample an (H, W, C) image at continuous pixel coordinates (pixel centres at +0.5)."""
    coords = [uv[:, 1] - 0.5, uv[:, 0] - 0.5]
    return np.stack([map_coordinates(img[..., c], coords, order=order, mode="nearest") for c in range(img.shape[2])], -1)


def render_directions(img, pose: EyePose, intr: Intrinsics, cornea: CorneaModel, limbus_valid, dirs, order: int = 1,
                      image_mask: np.ndarray | None = None):
    """Colours for world directions (N, 3), plus a mask of directions the cornea actually shows.

    limbus_valid is the observed limbus ellipse shrunk by a small margin: only image points inside it
    are trusted (outside it the photo shows sclera, and the rim mixes both). image_mask, if given,
    further limits sampling to those photo pixels (e.g. the eye opening, so eyelids are not sampled)."""
    uv, ok = inverse_map(pose, intr, cornea, dirs)
    ok &= ellipse_signed_value(limbus_valid, uv[:, 0], uv[:, 1]) < 0
    if image_mask is not None:
        j = np.clip(np.floor(uv[:, 0]).astype(int), 0, image_mask.shape[1] - 1)
        i = np.clip(np.floor(uv[:, 1]).astype(int), 0, image_mask.shape[0] - 1)
        ok &= image_mask[i, j]
    cols = np.zeros((len(dirs), img.shape[2]))
    if ok.any():
        cols[ok] = sample_image(img, uv[ok], order)
    return cols, ok


def render_view(img, pose, intr, cornea, limbus_valid, view: ViewSpec, order: int = 1, image_mask=None):
    cols, ok = render_directions(img, pose, intr, cornea, limbus_valid, view.directions(), order, image_mask)
    return cols.reshape(view.height, view.width, -1), ok.reshape(view.height, view.width)


def fill_nearest(image: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Fill uncovered pixels with the nearest covered one (for full-image metrics)."""
    if covered.all() or not covered.any():
        return image
    idx = distance_transform_edt(~covered, return_distances=False, return_indices=True)
    return image[idx[0], idx[1]]


def panorama_directions(pose: EyePose, width: int = 1024, height: int = 512, up_hint=IMAGE_UP) -> np.ndarray:
    """Equirectangular directions centred on the direction from the eye to the camera.
    Longitude grows to the right of the panorama, latitude upwards."""
    fwd = unit(-pose.apex)
    right = unit(np.cross(fwd, up_hint))
    up = np.cross(right, fwd)
    lon = (np.arange(width) + 0.5) / width * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(height) + 0.5) / height * np.pi
    lon, lat = np.meshgrid(lon, lat)
    d = (np.cos(lat) * np.sin(lon))[..., None] * right + np.sin(lat)[..., None] * up + (np.cos(lat) * np.cos(lon))[..., None] * fwd
    return d.reshape(-1, 3)


def render_panorama(img, pose, intr, cornea, limbus_valid, width: int = 1024, height: int = 512, order: int = 1, image_mask=None):
    """Panorama of everything the cornea reflects; uncovered directions stay black (not filled)."""
    cols, ok = render_directions(img, pose, intr, cornea, limbus_valid, panorama_directions(pose, width, height), order, image_mask)
    return cols.reshape(height, width, -1), ok.reshape(height, width)


def to_uint8(image: np.ndarray) -> np.ndarray:
    return np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)
