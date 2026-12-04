"""EllSeg (eyenerf/ellseg, RITnet_v3 'all' weights) as an optional limbus initialiser.

Only the network's forward pass is used (enc -> elReg -> dec), exactly as ellseg/evaluate_ellseg.py
L103-137 does with --ellseg_ellipses 1: the iris centre is a soft-argmax over "not background" and the
axes and angle come from the ellipse-regression head.

The ellseg modules import OpenCV, scikit-learn and matplotlib at import time although inference never
calls them. When those packages are missing we register inert stand-in modules (with a module spec, which
torch._dynamo requires); torch and torchvision are imported first so their own checks see the real
environment.

Measured on the synthetic data: EllSeg fails on the perfect-mirror cornea of synth_mirror (centre off by
37-60 px) but is a usable coarse start on synth_myroom, where the dark iris is visible. predict() therefore
reports whether its answer is plausible next to the dark-region estimate.
"""

from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ELLSEG_PARENT = REPO / "eyenerf"
ELLSEG_DIR = ELLSEG_PARENT / "ellseg"
WEIGHTS = ELLSEG_DIR / "weights" / "all.git_ok"

_STUBS = ["cv2", "sklearn", "sklearn.metrics", "sklearn.utils", "sklearn.utils.extmath", "matplotlib", "matplotlib.pyplot"]


def _install_import_stubs() -> list[str]:
    import torch  # noqa: F401  (import the real heavy packages before any stub exists)
    import torchvision  # noqa: F401

    created = []
    for name in _STUBS:
        try:
            __import__(name)
        except ImportError:
            mod = types.ModuleType(name)
            mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
            sys.modules[name] = mod
            created.append(name)
    for name in created:  # link children to parents and add the attributes used at import time
        parent, _, child = name.rpartition(".")
        if parent in sys.modules:
            setattr(sys.modules[parent], child, sys.modules[name])
    if "sklearn.utils.extmath" in created:
        sys.modules["sklearn.utils.extmath"].cartesian = None
    if "matplotlib" in created:
        sys.modules["matplotlib"].use = lambda *a, **k: None
    return created


class EllSeg:
    def __init__(self, device: str | None = None, train_bn: bool = False):
        self.stubbed = _install_import_stubs()
        for p in (str(ELLSEG_PARENT), str(ELLSEG_DIR)):
            if p in sys.path:
                sys.path.remove(p)
        sys.path.insert(0, str(ELLSEG_PARENT))
        sys.path.insert(0, str(ELLSEG_DIR))  # 'loss', 'helperfunctions' are generic names: put ellseg first
        import torch

        dont_write = sys.dont_write_bytecode
        sys.dont_write_bytecode = True  # do not leave __pycache__ folders inside the eyenerf submodule
        try:
            import loss
            from ellseg.models.RITnet_v3 import DenseNet2D
            from helperfunctions import my_ellipse
        finally:
            sys.dont_write_bytecode = dont_write

        if Path(loss.__file__).resolve().parent != ELLSEG_DIR.resolve():
            raise ImportError(f"'loss' resolved to {loss.__file__}, not EllSeg's")
        self.torch, self.get_seg2ptLoss, self.my_ellipse = torch, loss.get_seg2ptLoss, my_ellipse
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        net = DenseNet2D()
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)["state_dict"]
        net.load_state_dict(state, strict=True)
        # The network is InstanceNorm throughout except two BatchNorm layers; the repo's evaluate script
        # never calls eval(), ellseg/test.py does. Default to eval().
        self.net = net.to(self.device).train(train_bn)

    def predict(self, img: np.ndarray, coarse: tuple[float, float, float], crop_scale: float = 4.0) -> dict:
        """Iris ellipse (cx, cy, a, b, theta) in the photo's continuous pixel coordinates.

        img: float RGB in [0, 1]; coarse: (cx, cy, r) from the dark-region finder, used to frame a 4:3
        crop of about crop_scale * r by 0.75 of that, resized to the network's 320 x 240 input.
        """
        from PIL import Image

        from geometry import normalise_ellipse

        cx, cy, r = coarse
        cw = int(round(crop_scale * r))
        ch = int(round(0.75 * cw))
        x0, y0 = int(round(cx - cw / 2)), int(round(cy - ch / 2))
        lum = img.mean(-1)
        crop = np.ones((ch, cw))  # outside the photo: white, like sclera
        H, W = lum.shape
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + cw, W), min(y0 + ch, H)
        crop[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = lum[sy0:sy1, sx0:sx1]
        crop[crop <= 0.0] = 1.0  # unrendered (exactly black) pixels of synthetic frames: paint as sclera
        g = np.asarray(Image.fromarray(crop.astype(np.float32), mode="F").resize((320, 240), Image.LANCZOS), dtype=np.float64)
        t = self.torch.from_numpy(((g - g.mean()) / g.std()).astype(np.float32))[None, None].to(self.device)
        with self.torch.no_grad():
            x4, x3, x2, x1, x = self.net.enc(t)
            el = self.net.elReg(x, 0)
            seg = self.net.dec(x4, x3, x2, x1, x)
        seg, el = seg.cpu(), el.squeeze().cpu()
        _, centre = self.get_seg2ptLoss(-seg[:, 0, ...], self.torch.zeros(2), temperature=4)
        prm = self.torch.cat([centre.squeeze(), el[2:5]]).numpy()
        Hn = np.array([[160.0, 0, 160.0], [0, 120.0, 120.0], [0, 0, 1.0]])
        ex, ey, ea, eb, eth = self.my_ellipse(prm).transform(Hn)[0][:5]
        # network pixel indices -> continuous crop coords (+0.5) -> photo coords
        s_x, s_y = cw / 320.0, ch / 240.0
        e = normalise_ellipse([x0 + (ex + 0.5) * s_x, y0 + (ey + 0.5) * s_y, abs(ea) * s_x, abs(eb) * s_y, eth])
        r_e = 0.5 * (e[2] + e[3])
        accepted = bool(np.hypot(e[0] - cx, e[1] - cy) < 0.5 * r and 0.7 * r < r_e < 1.5 * r)
        iris_fraction = float((seg.argmax(1) > 0).float().mean())
        return {"ellipse": e, "circle": (float(e[0]), float(e[1]), float(r_e)), "accepted": accepted, "iris_fraction": iris_fraction}
