"""MediaPipe Face Mesh front end for real photos: eye location, eyelid mask and the tilt-sign cue.

What it gives the pipeline
  1. Eye location. The iris landmarks (468-477, refine_landmarks=True) give a coarse limbus circle
     for refine_limbus, so photos with a face in them no longer depend on the dark-region finder.
  2. Eyelid mask. The eye-contour landmarks outline the visible part of the eye. Limbus edge points
     outside it (eyelid and lash edges) are dropped, and the renderer does not sample skin.
  3. Tilt-sign cue. One limbus ellipse fits two mirror-image poses (b0 / b1) whose eyeballs sit on
     opposite sides of the limbus. The eye corners are fixed to the head, close to the eyeball centre,
     so the branch whose projected eyeball centre is nearer the corners' midpoint is chosen.

The cue's model: eyeball centre = corners' midpoint moved `eyeball_behind_corners_mm` into the head
(along the head's backward direction, from the mesh), then projected. That depth is not a published
constant (gaze-estimation work calibrates it per person); 3 mm is an anatomical estimate (cornea apex
~13 mm in front of the eyeball centre, corners' midpoint ~10 mm behind the apex). With a head facing
the camera it hardly matters; with a turned head it shifts the cue by depth x sin(head turn).

Landmark sets are taken by image side ("image_left" = the eye on the left of the photo), which avoids
the subject-left / viewer-left naming confusion.

MediaPipe API: the legacy mp.solutions.face_mesh (bundled model, mediapipe 0.10.x) is used when
present. Newer releases without it need the Tasks model file: pass model_path (face_landmarker.task).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from geometry import CorneaModel, EyePose, Intrinsics, unit

# Face Mesh indices (refine_landmarks=True gives 478 points).
EYE_SETS = {
    # iris centre, iris contour, outer/inner corners, eye contour (closed loop, upper then lower lid)
    "a": dict(iris_c=468, iris=[469, 470, 471, 472], corners=[33, 133],
              contour=[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]),
    "b": dict(iris_c=473, iris=[474, 475, 476, 477], corners=[263, 362],
              contour=[263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]),
}
FOREHEAD, CHIN = 10, 152


@dataclass
class EyeObservation:
    side: str  # "image_left" or "image_right"
    iris_centre: np.ndarray  # (2,) continuous pixel coords
    iris_radius: float  # px, mean distance of the 4 iris contour points to the centre
    corners: np.ndarray  # (2, 2)
    contour: np.ndarray  # (16, 2) eyelid outline
    head_forward: np.ndarray  # (3,) unit, camera frame, out of the face (towards the camera: z < 0)

    @property
    def corner_mid(self) -> np.ndarray:
        return self.corners.mean(0)

    @property
    def coarse_circle(self) -> tuple[float, float, float]:
        return float(self.iris_centre[0]), float(self.iris_centre[1]), float(self.iris_radius)

    def aperture_mask(self, shape: tuple[int, int], erode_px: float = 0.0) -> np.ndarray:
        """Boolean image of the visible eye opening (inside the eyelid contour), optionally eroded."""
        from PIL import Image, ImageDraw

        H, W = shape[:2]
        im = Image.new("1", (W, H), 0)
        # PIL polygon vertices are pixel-index coordinates: continuous - 0.5
        ImageDraw.Draw(im).polygon([(float(x) - 0.5, float(y) - 0.5) for x, y in self.contour], fill=1)
        m = np.asarray(im, dtype=bool)
        if erode_px > 0:
            m = ndi.distance_transform_edt(m) > erode_px
        return m

    def to_dict(self) -> dict:
        return {
            "side": self.side,
            "iris_centre_px": self.iris_centre.tolist(),
            "iris_radius_px": self.iris_radius,
            "corners_px": self.corners.tolist(),
            "head_forward": self.head_forward.tolist(),
        }


def _landmarks_px(img_u8: np.ndarray, model_path: str | None) -> np.ndarray | None:
    """(478, 3) landmarks: x, y in continuous pixels, z in the same pixel units (smaller = closer)."""
    H, W = img_u8.shape[:2]
    S = max(H, W)
    sq = np.zeros((S, S, 3), np.uint8)  # pad to a square: the legacy graph assumes a square ROI
    sq[:H, :W] = img_u8
    import mediapipe as mp

    if model_path is None and hasattr(mp, "solutions"):
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as fm:
            res = fm.process(sq)
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0].landmark
    else:
        if model_path is None:
            raise RuntimeError("this mediapipe has no mp.solutions; pass --mp-model face_landmarker.task")
        from mediapipe.tasks.python import BaseOptions, vision

        opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path)), num_faces=1)
        with vision.FaceLandmarker.create_from_options(opts) as fl:
            res = fl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=sq))
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]
    return np.array([[p.x * S, p.y * S, p.z * S] for p in lm], dtype=np.float64)


def head_forward(P: np.ndarray) -> np.ndarray:
    """Unit vector out of the face (camera frame, x right, y down, z forward), from the mesh.

    Face Mesh z is a weak-perspective depth in pixel units, so this is the head's orientation as the
    mesh models it, good to a few degrees, not a calibrated head pose."""
    across = unit(P[263] - P[33])  # image-right eye corner minus image-left one
    down = unit(P[CHIN] - P[FOREHEAD])
    f = unit(np.cross(across, down))
    return f if f[2] < 0 else -f


def detect_eyes(img: np.ndarray, model_path: str | None = None) -> list[EyeObservation]:
    """Both eyes of the most prominent face, left to right in the image. Empty list if no face."""
    u8 = np.round(np.clip(img[..., :3], 0, 1) * 255).astype(np.uint8) if img.dtype != np.uint8 else img[..., :3]
    P = _landmarks_px(np.ascontiguousarray(u8), model_path)
    if P is None or len(P) < 478:
        return []
    fwd = head_forward(P)
    eyes = []
    for s in EYE_SETS.values():
        c = P[s["iris_c"], :2]
        ring = P[s["iris"], :2]
        eyes.append(EyeObservation("", c, float(np.linalg.norm(ring - c, axis=1).mean()), P[s["corners"], :2], P[s["contour"], :2], fwd))
    eyes.sort(key=lambda e: e.iris_centre[0])
    eyes[0].side, eyes[1].side = "image_left", "image_right"
    return eyes


def pick_eye(eyes: list[EyeObservation], which: str = "auto") -> EyeObservation:
    """'auto' takes the eye with the larger iris (closer to the camera / less foreshortened)."""
    if which == "auto":
        return max(eyes, key=lambda e: e.iris_radius)
    return next(e for e in eyes if e.side == which)


def eyeball_centre_image(eye: EyeObservation, cornea: CorneaModel, depth_mm: float) -> np.ndarray:
    """Where the eyeball centre should appear: corners' midpoint, pushed depth_mm into the head.
    Weak perspective at the eye, with the scale taken from the iris (limbus radius in mm / px)."""
    px_per_mm = eye.iris_radius / cornea.limbus_radius
    return eye.corner_mid - depth_mm * px_per_mm * eye.head_forward[:2]


def choose_branch(cands: dict[str, EyePose], cue_xy: np.ndarray, intr: Intrinsics, cornea: CorneaModel,
                  px_per_mm: float, cue_sigma_mm: float = 1.5) -> dict:
    """Pick b0 or b1 from an image position of the eyeball centre.

    Both branches share the limbus centre; their eyeball centres project to opposite sides of it. The
    cue is projected onto the line through the two predictions and compared with their midpoint.
    p_correct = Phi(|offset| / sigma) treats the cue's error as Gaussian with cue_sigma_mm (landmark
    noise, corners-vs-eyeball anatomy and head-pose error together; 1.5 mm matches the simulation in
    selftest.py). Near-frontal eyes give p ~ 0.5: the branches then nearly coincide, so the choice
    matters little."""
    from math import erf, sqrt

    E = {k: intr.project(cands[k].eyeball_centre(cornea)) for k in ("b0", "b1")}
    sep = E["b0"] - E["b1"]
    n = float(np.linalg.norm(sep))
    if n < 1e-9:
        return {"branch": "b0", "p_correct": 0.5, "separation_px": 0.0}
    u = sep / n
    w = cue_xy - 0.5 * (E["b0"] + E["b1"])
    t = float(w @ u)
    z = abs(t) / (cue_sigma_mm * px_per_mm)
    return {
        "branch": "b0" if t > 0 else "b1",
        "p_correct": 0.5 * (1 + erf(z / sqrt(2))),
        "separation_px": n,
        "cue_offset_px": t,
        "off_line_px": float(abs(u[0] * w[1] - u[1] * w[0])),
        "cue_px": [float(v) for v in cue_xy],
        "predicted_px": {k: v.tolist() for k, v in E.items()},
        "cue_sigma_mm": cue_sigma_mm,
    }


def fit_photo_eye(img: np.ndarray, which: str = "auto", model_path: str | None = None):
    """MediaPipe -> eye, eye-opening mask, limbus fit (photo edge parameters, eyelids masked).

    Returns (eye, aperture, fit) or raises RuntimeError with a reason."""
    from limbus import photo_edge_params, refine_limbus

    eyes = detect_eyes(img, model_path)
    if not eyes:
        raise RuntimeError("MediaPipe found no face")
    eye = pick_eye(eyes, which)
    # eye opening, shrunk a little so lid and lash edges right at the contour are excluded too
    aperture = eye.aperture_mask(img.shape, erode_px=max(1.0, 0.06 * eye.iris_radius))
    fit = refine_limbus(img, eye.coarse_circle, photo_edge_params(img, eye.coarse_circle, aperture), "mediapipe", aperture)
    fit.extra["eyes_found"] = [e.side for e in eyes]
    return eye, aperture, fit
