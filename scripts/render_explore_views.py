"""Explore a trained EyeNeRF reconstruction without the viewer (for GPUs too small for viewer + model).

Loads a finished run once, works out where the reconstruction is valid, and renders it from there:
the scene is only constrained inside the cone of rays reflected off the cornea, seen from roughly
where the corneas were. Cameras are placed at the mean reflected-ray origin, looking along the mean
reflected direction, with "up" taken from the camera that photographed the eyes (the same camera
math as eyenerf/eyenerf/diffusion_guidance.py, _auto_cameras).

Output sets (--sets, default all):
    overview/   one wide view covering the whole reflected cone
    grid/       look-around from the centre: yaw x pitch views with a narrower FOV, plus contact_sheet.png
    sweep/      a smooth path (gaze traces an ellipse inside the cone, position moves a little for
                parallax) as frames and sweep.mp4
plus region.json (the estimated cone) and cameras.json (every camera, to re-render one at a higher --side).

VRAM: only the model is put on the GPU (~0.1 GB, plus rendering). Estimating the cone needs EyeNeRF's
full-resolution training geometry once per checkpoint (as much memory as training used); it is freed
right after and cached in <output>/region.json, so later runs into the same folder skip it.
--region-device cpu builds it in RAM instead (~23 GB for 30 5000x3334 images).

Run from eyenerf/ (EyeNeRF opens ./config_hash.json from the working directory), with ns-train stopped:
    python ../scripts/render_explore_views.py --load-config <run>/config.yml --output <folder>
    # then e.g. a sharper, longer sweep, reusing the cached cone:
    python ../scripts/render_explore_views.py --load-config <run>/config.yml --output <folder> --sets sweep --side 768 --frames 180
"""

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.utils.eval_utils import eval_setup


# ---------------------------------------------------------------------------------------- region
REGION_TENSORS = ("center", "forward", "right", "up")


def build_train_rays(pipeline, ckpt_path: Path, device: str):
    """Run EyeNeRF's setup_train (reflected-ray geometry for every eye image) and restore the trained
    cornea poses from the checkpoint. The pipeline is loaded in inference mode, which skips this:
    at full resolution it is ~13 GB for 30 5000x3334 images, while rendering needs ~0.1 GB."""
    dm = pipeline.datamanager
    dm.device = device
    cuda = torch.Tensor.cuda
    if device == "cpu":  # setup_train hard-codes .cuda() on several tensors
        torch.Tensor.cuda = lambda self, *a, **k: self
    try:
        dm.setup_train()
    finally:
        torch.Tensor.cuda = cuda
    state = torch.load(ckpt_path, map_location=device, weights_only=False)["pipeline"]
    poses = {k[len("datamanager."):]: v for k, v in state.items() if k.startswith("datamanager.train_")}
    missing = [k for k in dm.load_state_dict(poses, strict=False).missing_keys if k.startswith("train_")]
    if missing or not poses:
        print(f"warning: trained cornea poses not restored (missing {missing}); the cone uses the initial poses")


def free_train_rays(pipeline):
    dm = pipeline.datamanager
    for name in ("train_image_dataloader", "iter_train_image_dataloader", "geom_data", "cornea_rays_o",
                 "actual_masks", "orig_masks", "nonzero_indices", "center_points", "center_rays_d"):
        if hasattr(dm, name):
            setattr(dm, name, None)
    gc.collect()
    torch.cuda.empty_cache()


def save_region(region: dict, path: Path, extra: dict):
    info = {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in region.items()}
    info.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def load_region(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        info = json.load(f)
    return {k: (torch.tensor(v) if k in REGION_TENSORS else v) for k, v in info.items()}


@torch.no_grad()
def estimate_region(datamanager, batches: int, fov_quantile: float, min_half_fov: float, max_half_fov: float) -> dict:
    """Centre, axes, per-axis half-FOV and origin spread of the reflected training rays."""
    origins, dirs = [], []
    for _ in range(batches):
        rb, _ = datamanager.next_train(0)
        origins.append(rb.origins.detach().float())
        dirs.append(rb.directions.detach().float())
    o = torch.cat(origins)
    d = F.normalize(torch.cat(dirs), dim=-1)

    center = o.mean(0)
    fwd = F.normalize(d.mean(0), dim=0)
    c2w_train = datamanager.train_dataparser_outputs.cameras.camera_to_worlds.to(o.device).float()
    up = F.normalize(c2w_train[:, :3, 1].mean(0), dim=0)
    if abs(float(up @ fwd)) > 0.95:
        up = torch.tensor([0.0, 0.0, 1.0], device=o.device)
    right = F.normalize(torch.linalg.cross(fwd, up), dim=0)
    up = torch.linalg.cross(right, fwd)

    df = d @ fwd
    keep = df > 0.1
    tmin, tmax = math.tan(math.radians(min_half_fov)), math.tan(math.radians(max_half_fov))
    tan_x = float(torch.quantile(((d[keep] @ right) / df[keep]).abs(), fov_quantile).clamp(tmin, tmax))
    tan_y = float(torch.quantile(((d[keep] @ up) / df[keep]).abs(), fov_quantile).clamp(tmin, tmax))

    rel = o - center
    return {
        "center": center.cpu(), "forward": fwd.cpu(), "right": right.cpu(), "up": up.cpu(),
        "tan_x": tan_x, "tan_y": tan_y,
        "std_right": float((rel @ right).std()), "std_up": float((rel @ up).std()),
        "std_forward": float((rel @ fwd).std()), "num_rays": int(o.shape[0]),
    }


def image_size(tan_x: float, tan_y: float, side: int):
    if tan_x >= tan_y:
        return side, max(64, int(round(side * tan_y / tan_x / 8)) * 8)
    return max(64, int(round(side * tan_x / tan_y / 8)) * 8), side


def make_c2w(region: dict, yaw: float, pitch: float, offset=(0.0, 0.0, 0.0)) -> torch.Tensor:
    """3x4 nerfstudio (OpenGL) c2w at centre + offset (in right/up/forward units), turned by yaw/pitch (radians)."""
    r, u, f = region["right"], region["up"], region["forward"]
    f_k = F.normalize(f + math.tan(yaw) * r + math.tan(pitch) * u, dim=0)
    r_k = F.normalize(torch.linalg.cross(f_k, u), dim=0)
    u_k = torch.linalg.cross(r_k, f_k)
    pos = region["center"] + offset[0] * r + offset[1] * u + offset[2] * f
    return torch.stack([r_k, u_k, -f_k, pos], dim=1)


def make_cameras(c2ws, tan_x: float, tan_y: float, side: int) -> Cameras:
    w, h = image_size(tan_x, tan_y, side)
    focal = (w / 2) / tan_x
    return Cameras(
        camera_to_worlds=torch.stack(c2ws), fx=focal, fy=focal, cx=w / 2, cy=h / 2,
        width=w, height=h, camera_type=CameraType.PERSPECTIVE,
    )


# ---------------------------------------------------------------------------------------- render
@torch.no_grad()
def render_one(pipeline, cameras: Cameras, i: int) -> np.ndarray:
    out = pipeline.model.get_outputs_for_camera(cameras[i:i + 1].to(pipeline.device))
    return out["rgb"].float().clamp(0, 1).cpu().numpy()


def to_uint8(rgb: np.ndarray, gain: float) -> np.ndarray:
    return (np.clip(rgb * gain, 0, 1) * 255).round().astype(np.uint8)


def render_set(pipeline, cameras: Cameras, names, out_dir: Path, gain: float, log: list):
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, name in enumerate(names):
        img = to_uint8(render_one(pipeline, cameras, i), gain)
        Image.fromarray(img).save(out_dir / name)
        frames.append(img)
        c = cameras[i]
        log.append({
            "file": str(out_dir.name + "/" + name),
            "camera_to_world": c.camera_to_worlds.tolist(),
            "fx": float(c.fx), "fy": float(c.fy), "cx": float(c.cx), "cy": float(c.cy),
            "width": int(c.width), "height": int(c.height),
        })
        print(f"  {out_dir.name}/{name}")
    torch.cuda.empty_cache()
    return frames


def contact_sheet(frames, labels, cols: int, path: Path):
    h, w = frames[0].shape[:2]
    pad, text_h = 4, 14
    rows = math.ceil(len(frames) / cols)
    sheet = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + text_h + pad) + pad), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    for k, (img, label) in enumerate(zip(frames, labels)):
        x = pad + (k % cols) * (w + pad)
        y = pad + (k // cols) * (h + text_h + pad)
        sheet.paste(Image.fromarray(img), (x, y + text_h))
        draw.text((x + 2, y), label, fill=(220, 220, 220))
    sheet.save(path)


def write_video(frames, path: Path, fps: int):
    try:
        import mediapy
        mediapy.write_video(str(path), frames, fps=fps)
        print(f"  {path.parent.name}/{path.name}")
    except Exception as e:  # mediapy or ffmpeg missing
        print(f"  could not write {path.name} ({e}); make it with:\n"
              f"    ffmpeg -framerate {fps} -i {path.parent}/%04d.png -pix_fmt yuv420p {path}")


# ---------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--load-config", type=Path, required=True, help="<run>/config.yml")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sets", default="overview,grid,sweep", help="Comma-separated subset of overview,grid,sweep.")
    p.add_argument("--side", type=int, default=512, help="Long side of every image, in pixels.")
    p.add_argument("--rays-per-chunk", type=int, default=4096,
                   help="Rays per batch. Lower it if you run out of VRAM (32768 crashed tiny-cuda-nn on an RTX 5060 Ti).")
    p.add_argument("--region", type=Path, default=None,
                   help="region.json from an earlier run: skips building the training geometry (default: reuse "
                        "<output>/region.json if it was made from the same checkpoint).")
    p.add_argument("--region-device", choices=["cuda", "cpu"], default="cuda",
                   help="Where to build the training geometry for the cone estimate, once: 'cuda' needs about as much "
                        "VRAM as training did, 'cpu' needs that much RAM instead (~23 GB for 30 5000x3334 images).")
    p.add_argument("--ray-batches", type=int, default=16, help="Training ray batches sampled to estimate the cone.")
    p.add_argument("--fov-quantile", type=float, default=0.9, help="The cone covers this quantile of reflected-ray angles.")
    p.add_argument("--max-half-fov", type=float, default=60.0, help="Clamp of the cone's half FOV, in degrees.")
    p.add_argument("--grid", default="5x3", help="Look-around grid: yaw steps x pitch steps.")
    p.add_argument("--zoom", type=float, default=2.0, help="Grid views have the cone's FOV divided by this.")
    p.add_argument("--frames", type=int, default=90, help="Frames in the sweep.")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--sweep-gaze", type=float, default=0.4, help="Sweep gaze amplitude, as a fraction of the cone's half FOV.")
    p.add_argument("--sweep-zoom", type=float, default=1.5, help="Sweep views have the cone's FOV divided by this.")
    p.add_argument("--parallax", type=float, default=1.0,
                   help="Sweep position amplitude, in standard deviations of the cornea positions (0 = rotate only).")
    p.add_argument("--gain", default="auto",
                   help="Brightness multiplier for all images; 'auto' maps the overview's 99th percentile to 0.9.")
    args = p.parse_args()
    sets = {s.strip() for s in args.sets.split(",") if s.strip()}
    unknown = sets - {"overview", "grid", "sweep"}
    if unknown:
        p.error(f"unknown sets: {sorted(unknown)}")
    nx, ny = (int(v) for v in args.grid.lower().split("x"))

    # inference mode: only the model goes to the GPU (the training geometry is built below, if needed)
    _, pipeline, ckpt_path, step = eval_setup(args.load_config, eval_num_rays_per_chunk=args.rays_per_chunk,
                                              test_mode="inference")
    pipeline.eval()
    args.output.mkdir(parents=True, exist_ok=True)

    cached = args.region or args.output / "region.json"
    if cached.exists() and (args.region or load_region(cached).get("checkpoint") == str(ckpt_path)):
        region = load_region(cached)
        print(f"cone from {cached}")
    else:
        if args.region:
            p.error(f"{args.region} does not exist")
        print(f"building the training geometry on {args.region_device} to estimate the cone (once per checkpoint)")
        build_train_rays(pipeline, ckpt_path, pipeline.device if args.region_device == "cuda" else "cpu")
        region = estimate_region(pipeline.datamanager, args.ray_batches, args.fov_quantile, 10.0, args.max_half_fov)
        free_train_rays(pipeline)
    tan_x, tan_y = region["tan_x"], region["tan_y"]
    ax, ay = math.atan(tan_x), math.atan(tan_y)
    print(f"checkpoint step {step}; cone from {region['num_rays']} reflected rays: "
          f"half-FOV x {math.degrees(ax):.1f} deg, y {math.degrees(ay):.1f} deg; "
          f"cornea spread (std) right {region['std_right']:.4f}, up {region['std_up']:.4f}")
    save_region(region, args.output / "region.json", {
        "half_fov_x_deg": math.degrees(ax), "half_fov_y_deg": math.degrees(ay),
        "step": step, "checkpoint": str(ckpt_path)})

    log = []
    overview = make_cameras([make_c2w(region, 0.0, 0.0)], tan_x, tan_y, args.side)

    # exposure: one gain for everything, so the sets and the sweep frames stay comparable
    if args.gain == "auto":
        rgb = render_one(pipeline, overview, 0)
        p99 = float(np.percentile(rgb.max(-1), 99))
        gain = float(np.clip(0.9 / max(p99, 1e-4), 1.0, 100.0))
        print(f"auto gain {gain:.2f} (overview 99th percentile {p99:.4f})")
    else:
        gain = float(args.gain)

    if "overview" in sets:
        print("overview")
        render_set(pipeline, overview, ["overview.png"], args.output / "overview", gain, log)

    if "grid" in sets:
        # tile centres spread so the outermost tiles touch the cone's edge
        gx, gy = math.atan(tan_x / args.zoom), math.atan(tan_y / args.zoom)
        yaws = np.linspace(-1, 1, nx) * max(ax - gx, 0.0) if nx > 1 else np.zeros(1)
        pitches = np.linspace(1, -1, ny) * max(ay - gy, 0.0) if ny > 1 else np.zeros(1)  # top row first
        c2ws, names, labels = [], [], []
        for pitch in pitches:
            for yaw in yaws:
                c2ws.append(make_c2w(region, float(yaw), float(pitch)))
                yd, pd = math.degrees(yaw), math.degrees(pitch)
                names.append(f"grid_y{yd:+05.1f}_p{pd:+05.1f}.png")
                labels.append(f"yaw {yd:+.1f}  pitch {pd:+.1f}")
        print(f"grid {nx}x{ny}")
        frames = render_set(pipeline, make_cameras(c2ws, tan_x / args.zoom, tan_y / args.zoom, args.side),
                            names, args.output / "grid", gain, log)
        contact_sheet(frames, labels, nx, args.output / "grid" / "contact_sheet.png")
        print("  grid/contact_sheet.png")

    if "sweep" in sets:
        c2ws = []
        for k in range(args.frames):
            t = 2 * math.pi * k / args.frames
            yaw, pitch = args.sweep_gaze * ax * math.cos(t), args.sweep_gaze * ay * math.sin(t)
            off = (args.parallax * region["std_right"] * math.cos(t), args.parallax * region["std_up"] * math.sin(t), 0.0)
            c2ws.append(make_c2w(region, yaw, pitch, off))
        print(f"sweep ({args.frames} frames)")
        frames = render_set(pipeline, make_cameras(c2ws, tan_x / args.sweep_zoom, tan_y / args.sweep_zoom, args.side),
                            [f"{k:04d}.png" for k in range(args.frames)], args.output / "sweep", gain, log)
        write_video(frames, args.output / "sweep" / "sweep.mp4", args.fps)

    with open(args.output / "cameras.json", "w", encoding="utf-8") as f:
        json.dump({"gain": gain, "step": step, "cameras": log}, f, indent=2)
    print(f"done -> {args.output}")


if __name__ == "__main__":
    main()
