"""Render a trained EyeNeRF model at its dataset's test (ground-truth) cameras.

`ns-render dataset` refuses EyeNeRF's custom data manager (it asserts a built-in
VanillaDataManagerConfig), so this does the same job directly: load the run, take the
test-split cameras, render each one and save it as <output>/<gt image stem>.png, so the
files line up with the GT images for diffusion/evaluate.py.

Run from eyenerf/ (EyeNeRF opens ./config_hash.json from the working directory):
    python ../scripts/render_test_views.py --load-config <run>/config.yml --output <folder>
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from nerfstudio.utils.eval_utils import eval_setup


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--load-config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rays-per-chunk", type=int, default=4096,
                   help="Rays per batch. 32768 failed in tiny-cuda-nn (CUDA_ERROR_NOT_READY) on an RTX 5060 Ti.")
    args = p.parse_args()

    _, pipeline, _, step = eval_setup(args.load_config, eval_num_rays_per_chunk=args.rays_per_chunk, test_mode="test")
    dataset = pipeline.datamanager.eval_dataset
    cameras = dataset.cameras.to(pipeline.device)
    names = [Path(f).stem for f in dataset._dataparser_outputs.image_filenames]
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"checkpoint step {step}: rendering {len(names)} test views")
    for i, name in enumerate(names):
        with torch.no_grad():
            out = pipeline.model.get_outputs_for_camera(cameras[i:i + 1])
        rgb = (out["rgb"].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        Image.fromarray(rgb).save(args.output / f"{name}.png")
        print(f"  {name}.png")


if __name__ == "__main__":
    main()
