"""Generate clearly labelled alternatives from an already flattened reflection."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def blend(source, candidate, strength):
    # Preserve broad shapes and colours from the input, bound added fine detail.
    def detail(image):
        return np.asarray(image, np.float32) - np.asarray(image.filter(ImageFilter.GaussianBlur(4)), np.float32)
    correction = np.clip(detail(candidate) - detail(source), -40, 40)
    return Image.fromarray(np.clip(np.asarray(source, np.float32) + strength * correction, 0, 255).round().astype('uint8'))


def choose_mode(free_gib, requested):
    if requested != 'auto':
        return requested
    # Conservative starting points, not minimum requirements.
    if free_gib >= 10:
        return 'cuda'
    return 'model' if free_gib >= 6 else 'sequential'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, help='Square flat PNG from the viewer')
    parser.add_argument('--out', type=Path, default=Path('outputs/diffusion'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=35)
    parser.add_argument('--strength', type=float, default=.55)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--offload', dest='mode', action='store_const', const='model')
    modes.add_argument('--mode', choices=['auto', 'cuda', 'model', 'sequential'])
    parser.set_defaults(mode='auto')
    parser.add_argument('--prompt', default='a photograph, natural colors, clear focus')
    args = parser.parse_args()
    if not 0 <= args.strength <= 1 or args.steps < 1:
        parser.error('Use strength from 0 to 1 and positive steps')
    source = Image.open(args.image).convert('RGBA')
    if source.width != source.height:
        parser.error('Use a square flattened reflection')
    if source.getchannel('A').getextrema()[0] != 255:
        parser.error('Transparent region detected. Recenter the reflection or decrease the field of view.')
    source = source.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS)
    import torch
    if not torch.cuda.is_available():
        parser.error('Run this optional pipeline on a CUDA GPU with CUDA-enabled PyTorch')
    free, total = torch.cuda.mem_get_info()
    mode = choose_mode(free / 2**30, args.mode)
    print(f'{torch.cuda.get_device_name()} | {free/2**30:.1f} GiB free of {total/2**30:.1f} GiB | mode {mode}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    from diffusers import StableDiffusionUpscalePipeline
    pipe = StableDiffusionUpscalePipeline.from_pretrained(
        'stabilityai/stable-diffusion-x4-upscaler', torch_dtype=torch.float16)
    if mode == 'sequential':
        pipe.enable_sequential_cpu_offload()
    elif mode == 'model':
        pipe.enable_model_cpu_offload()
    else:
        pipe.to('cuda')
    args.out.mkdir(parents=True, exist_ok=True)
    low = source.resize((128, 128), Image.Resampling.LANCZOS)
    for seed in (args.seed, args.seed + 1):
        result = pipe(prompt=args.prompt, image=low, noise_level=10, guidance_scale=4.0,
                      num_inference_steps=args.steps, generator=torch.Generator('cuda').manual_seed(seed))
        if result.nsfw_content_detected and result.nsfw_content_detected[0]:
            print(f'Skipping filtered candidate {seed}')
            continue
        candidate = result.images[0].convert('RGB')
        mixed = blend(source, candidate, args.strength)
        prefix = args.out / f'{args.image.stem}-{seed}'
        candidate.save(f'{prefix}-generated.png')
        mixed.save(f'{prefix}-ai-blend.png')
        board = Image.new('RGB', (1536, 548), '#f7f7ef')
        draw = ImageDraw.Draw(board)
        for i, (title, image) in enumerate([('Input', source), ('AI detail blend', mixed),
                                            (f'Diffusion estimate, seed {seed}', candidate)]):
            draw.text((i*512+12, 10), title, fill='#20392f')
            board.paste(image, (i*512, 36))
        board.save(f'{prefix}-comparison.png')
        print(f'{prefix}-comparison.png')
        print(f'Peak PyTorch allocation {torch.cuda.max_memory_allocated()/2**30:.2f} GiB')


if __name__ == '__main__':
    main()
