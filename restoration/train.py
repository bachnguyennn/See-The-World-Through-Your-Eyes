"""Train a small luminance residual network and export plain browser weights."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn


def network():
    return nn.Sequential(nn.Conv2d(1, 12, 5, padding=2, padding_mode='replicate'),
                         nn.ReLU(), nn.Conv2d(12, 8, 3, padding=1, padding_mode='replicate'),
                         nn.ReLU(), nn.Conv2d(8, 1, 3, padding=1, padding_mode='replicate'))


def examples(images, count, rng, device):
    pairs = []
    for _ in range(count):
        im = images[rng.integers(len(images))]
        h, w = im.shape
        side = rng.integers(48, min(180, h, w) + 1)
        x, y = rng.integers(w - side + 1), rng.integers(h - side + 1)
        patch = cv.resize(im[y:y+side, x:x+side], (48, 48), interpolation=cv.INTER_AREA)
        patch = np.rot90(patch, rng.integers(4)).astype(np.float32) / 255
        target = np.clip(patch * rng.uniform(.45, 1.1) + rng.uniform(-.08, .13), 0, 1)
        # Vary the effective sample grid, optical blur, read noise and interpolation.
        small = int(rng.integers(14, 45))
        low = cv.GaussianBlur(target, (0, 0), rng.uniform(.45, 1.6))
        low = cv.resize(low, (small, small), interpolation=cv.INTER_AREA)
        low += rng.normal(0, rng.uniform(0, .016), low.shape)
        low = cv.resize(low.clip(0, 1), (48, 48), interpolation=cv.INTER_LINEAR)
        pairs.append([low, target])
    a = torch.as_tensor(np.array(pairs), dtype=torch.float32, device=device)
    return a[:, :1], a[:, 1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--photos', type=Path, help='Optional additional sharp scene photos')
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--out', type=Path, default=Path(__file__).with_name('weights.json'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error('steps and batch must be positive')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    import skimage.data
    folder = Path(skimage.data.__file__).parent
    paths = [folder / name for name in ('astronaut.png','camera.png','chelsea.png','coffee.png',
             'coins.png','brick.png','grass.png','motorcycle_left.png','moon.png','horse.png')]
    if args.photos:
        extra = [p for p in args.photos.rglob('*') if p.suffix.lower() in ('.png','.jpg','.jpeg','.webp')]
        if not extra:
            parser.error('No photos found')
        paths.extend(extra)
    images = []
    for path in paths:
        im = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
        if im is not None and min(im.shape) >= 48:
            if max(im.shape) > 1024:
                scale = 1024 / max(im.shape)
                im = cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            images.append(im)
    if not images:
        parser.error('Supply sharp photos with --photos')
    valid = [cv.imread(str(folder / name), 0) for name in ('rocket.jpg','gravel.png','clock_motion.png')]
    valid = [im for im in valid if im is not None]
    if not valid:
        parser.error('Missing scikit-image example images for validation')
    vx, vy = examples(valid, 96, np.random.default_rng(7), args.device)
    model = network().to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=.00015)
    def psnr(a):
        return -10 * torch.log10((a - vy).square().mean()).item()
    best = psnr(vx)
    print(f'{args.device}, {len(images)} training images, validation baseline {best:.3f} dB', flush=True)
    saved = False
    for step in range(1, args.steps + 1):
        x, y = examples(images, args.batch, rng, args.device)
        pred = x + model(x)
        loss = (pred - y).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                score = psnr((vx + model(vx).clamp(-.15, .15)).clamp(0, 1))
            print(f'{step}: {score:.3f} dB', flush=True)
            if score > best:
                best = score
                layers = [dict(k=m.kernel_size[0], channels=m.out_channels,
                               w=m.weight.detach().cpu().flatten().tolist(),
                               b=m.bias.detach().cpu().tolist()) for m in model if isinstance(m, nn.Conv2d)]
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(layers, separators=(',', ':')))
                saved = True
    if not saved:
        raise SystemExit('No improvement over interpolation. No weights written.')


if __name__ == '__main__':
    main()
