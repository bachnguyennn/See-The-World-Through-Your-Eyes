"""Score b0/b1 choices (joint_branch.json, or a {frame: branch} dict) against a synthetic dataset's truth.

scene_info.json gives, per frame, the eye centre and gaze in world coordinates and the cornea apex in the
camera frame. The world-to-camera rotation is recovered from those (Procrustes, with the centre-to-apex
distance fitted too), then each frame's true limbus is projected, unprojected into b0/b1 and the true one
is the candidate closer to the true gaze.

    python flatten/score_branches.py data/synth_mirror data/results/synth_mirror/joint/joint_branch.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import CorneaModel, Intrinsics, pose_candidates, project_circle, unit  # noqa: E402


def truth(dataset: Path) -> dict[str, dict]:
    si = json.loads((dataset / "scene_info.json").read_text())
    intr = Intrinsics.from_transforms(dataset / "transforms_train.json")
    cornea = CorneaModel.from_scene_info(dataset / "scene_info.json")
    F = si["frames"]
    Ew = np.array([f["eye_center_world"] for f in F])
    Gw = np.array([f["gaze_world"] for f in F])
    Ac = np.array([f["apex_camera_m"] for f in F])
    best = None
    for d in np.linspace(0, 0.02, 401):
        P = Ew + d * Gw
        pm, am = P.mean(0), Ac.mean(0)
        U, _, Vt = np.linalg.svd((Ac - am).T @ (P - pm))
        R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        res = np.abs((P - pm) @ R.T + am - Ac).max()
        if best is None or res < best[0]:
            best = (res, R)
    if best[0] > 1e-4:
        raise RuntimeError(f"world-to-camera fit residual {best[0] * 1000:.2f} mm: scene_info is not a rigid camera")
    R = best[1]
    out = {}
    for f, gw, a in zip(F, Gw, Ac):
        g = unit(R @ gw)
        L = a * 1000 - cornea.t_b * g
        cands = pose_candidates(project_circle(L, g, cornea.limbus_radius, intr), intr, cornea)
        err = {b: float(np.degrees(np.arccos(np.clip(cands[b].gaze @ g, -1, 1)))) for b in cands}
        out[f["frame"]] = {"branch": min(err, key=err.get), "tilt_deg": float(np.degrees(np.arccos(np.clip(g @ unit(-L), -1, 1)))),
                           "wrong_branch_error_deg": max(err.values())}
    return out


def main() -> None:
    dataset, result = Path(sys.argv[1]), Path(sys.argv[2])
    T = truth(dataset)
    r = json.loads(result.read_text())
    chosen = {k: v["branch"] if isinstance(v, dict) else v for k, v in r.get("frames", r).items()}
    n = ok = 0
    for k in sorted(chosen):
        t = T[k]
        good = chosen[k] == t["branch"]
        n += 1
        ok += good
        m = r["frames"][k].get("margin") if "frames" in r else None
        print(f"{k}: tilt {t['tilt_deg']:5.1f}  truth {t['branch']}  chosen {chosen[k]}  {'ok   ' if good else 'WRONG'}"
              + (f"  margin {m:+.3f}" if m is not None else "") + ("" if good else f"  (gaze off {t['wrong_branch_error_deg']:.1f} deg)"))
    small = [k for k in chosen if T[k]["tilt_deg"] < 5]
    print(f"\n{ok}/{n} right; tilt >= 5 deg: {sum(chosen[k] == T[k]['branch'] for k in chosen if k not in small)}/{n - len(small)}, "
          f"tilt < 5 deg: {sum(chosen[k] == T[k]['branch'] for k in small)}/{len(small)}")


if __name__ == "__main__":
    main()
