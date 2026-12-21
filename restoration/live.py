"""Local webcam corneal preview and short, registered burst capture."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np

MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
SHA = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
TITLE = 'Eye reflection  /  Live'
COUNT = 12


def model_bytes(path):
    if path.exists():
        data = path.read_bytes()
    else:
        print('Downloading the MediaPipe face landmark model...', flush=True)
        with urllib.request.urlopen(MODEL, timeout=45) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError(f'Invalid Face Landmarker model at {path}')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def reflection_grid(size=256):
    # Same centred 70-degree inverse reflection as the browser viewer.
    axis = ((np.arange(size, dtype=np.float32) + .5) * 2 / size - 1) * np.tan(np.deg2rad(35))
    u, v = np.meshgrid(axis, axis)
    d = u*u + v*v
    limbus = np.sqrt(2*7.8*2.18 - .75*2.18**2)
    scale = 7.8 / (limbus * np.sqrt(.75*d + (np.sqrt(1+d)+1)**2))
    return np.stack((-u*scale, v*scale), axis=2).astype(np.float32)


GRID = reflection_grid()


@dataclass
class Sample:
    center: np.ndarray
    radius: float
    eye: np.ndarray
    flat: np.ndarray
    score: float


def extract(frame, points, side):
    iris, top, bottom = [(468, 159, 145), (473, 386, 374)][side]
    center = points[iris]
    radius = float(np.linalg.norm(points[iris+1:iris+5] - center, axis=1).mean())
    if radius < 6:
        return None, 'Move closer while keeping your face visible'
    if np.linalg.norm(points[top] - points[bottom]) < 1.05 * radius:
        return None, 'Open your eye and look toward the lens'
    h, w = frame.shape[:2]
    if np.any(center < radius) or np.any(center + radius >= [w, h]):
        return None, 'Keep your eye inside the frame'
    size = int(round(radius * 3.4))
    eye = cv.getRectSubPix(frame, (size, size), tuple(map(float, center)))
    flat = cv.remap(frame, GRID * radius + center.astype(np.float32), None, cv.INTER_LINEAR)
    gray = cv.cvtColor(flat, cv.COLOR_BGR2GRAY)
    if (gray > 249).mean() > .25:
        return None, 'Too much glare - lower the display brightness'
    # Measure gradients on a common grid, away from the lids.
    small = cv.resize(gray, (48, 48), interpolation=cv.INTER_AREA)[5:-5, 5:-5]
    score = float(cv.Laplacian(small, cv.CV_32F).var())
    return Sample(center, radius, eye, flat, score), 'Tracking'


def fuse(samples):
    ref = max(samples, key=lambda s: s.score)
    ref_gray = cv.cvtColor(ref.flat, cv.COLOR_BGR2GRAY)
    accepted = [ref.flat.astype(np.float32)]
    for item in samples:
        if item is ref or item.score < .35 * ref.score or abs(item.radius/ref.radius-1) > .12:
            continue
        gray = cv.cvtColor(item.flat, cv.COLOR_BGR2GRAY)
        template = gray[24:-24, 24:-24]
        if template.std() < 2:
            continue
        _, corr, _, (x, y) = cv.minMaxLoc(cv.matchTemplate(ref_gray, template, cv.TM_CCOEFF_NORMED))
        if corr < .83 or max(abs(x-24), abs(y-24)) >= 24:
            continue
        matrix = np.float32([[1, 0, x-24], [0, 1, y-24]])
        warped = cv.warpAffine(item.flat, matrix, (256, 256), borderMode=cv.BORDER_REFLECT)
        accepted.append(warped.astype(np.float32))
    stack = np.stack(accepted)
    # Restrict each contribution to reduce ghosting from moving reflections.
    delta = np.clip(stack - stack[0], -15, 15)
    merged = np.rint(stack[0] + delta.mean(0)).clip(0, 255).astype(np.uint8)
    return ref, merged, len(accepted)


def save_burst(samples, out, side):
    best, merged, used = fuse(samples)
    name = datetime.now().strftime('eye-%Y%m%d-%H%M%S-%f')
    folder = out / name
    folder.mkdir(parents=True)
    path = folder / f'{name}-flat.png'
    for dest, image in [(path, merged), (folder / 'best-flat.png', best.flat), (folder / 'eye.png', best.eye)]:
        ok, encoded = cv.imencode('.png', image)
        if not ok:
            raise OSError(f'Cannot encode {dest}')
        dest.write_bytes(encoded.tobytes())
    meta = dict(eye=['image-left', 'image-right'][side], iris_diameter_px=round(2*best.radius, 1),
                frames=len(samples), used=used, fov_deg=70, input_center_px=best.center.tolist())
    (folder / 'capture.json').write_text(json.dumps(meta, indent=2))
    print(f'Saved {path} ({used}/{len(samples)} frames)', flush=True)
    return path, merged, used


def panel(frame, sample, previous, side, message, status):
    canvas = np.full((560, 1176, 3), (32, 30, 24), np.uint8)
    mint, white = (164, 224, 133), (237, 244, 239)
    def label(text, x, y, color=white, size=.55):
        cv.putText(canvas, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, 1, cv.LINE_AA)
    label('EYE REFLECTION    /    LIVE', 22, 35, mint, .78)
    label(f'{frame.shape[1]} x {frame.shape[0]}    /    Image {"left" if side == 0 else "right"}', 870, 34)
    label('CAMERA', 22, 78)
    label('IRIS', 406, 78)
    label('FLAT VIEW', 660, 78)
    label('LAST CAPTURE', 914, 78)
    for x, width in [(22,368), (406,238), (660,238), (914,238)]:
        cv.rectangle(canvas, (x,94), (x+width-1,331), (20,18,14), -1)
    scale = min(368/frame.shape[1], 238/frame.shape[0])
    thumb = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    if sample:
        cv.circle(thumb, tuple(np.rint(sample.center*scale).astype(int)), max(4, round(sample.radius*scale)), mint, 1)
        crop = cv.resize(sample.eye, (238,238))
        cv.circle(crop, (119,119), round(238*sample.radius/sample.eye.shape[0]), mint, 1)
        canvas[94:332,406:644] = crop
        canvas[94:332,660:898] = cv.resize(sample.flat, (238,238))
        label(f'Iris diameter  {sample.radius*2:.0f} px', 406, 362, mint)
    if previous is not None:
        canvas[94:332,914:1152] = cv.resize(previous, (238,238))
    h,w = thumb.shape[:2]
    x,y = 22+(368-w)//2,94+(238-h)//2
    canvas[y:y+h,x:x+w] = thumb
    label(message, 22, 407, mint, .7)
    label(status, 22, 448)
    label('SPACE  Capture burst        E  Switch eye        G  Generate from last capture        Q  Quit', 22, 520)
    return canvas


def run(args, detector, mp, cap):
    side, timestamp, misses = 0, -1, 0
    burst = previous = saved = job = None
    status = 'Local preview. Keep the scene still during capture.'
    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError('No more frames. Check camera permissions, camera index or video length.')
        h,w = frame.shape[:2]
        preview = cv.resize(frame, (960, round(h*960/w)), interpolation=cv.INTER_AREA) if w>960 else frame
        timestamp = max(timestamp+1, int(time.monotonic()*1000))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv.cvtColor(preview, cv.COLOR_BGR2RGB))
        result = detector.detect_for_video(image, timestamp)
        sample, message = None, 'Face not detected - keep your whole face in view'
        if result.face_landmarks and len(result.face_landmarks[0]) >= 478:
            points = np.float32([(p.x*w, p.y*h) for p in result.face_landmarks[0]])
            sample, message = extract(frame, points, side)
        if args.headless and burst is None:
            burst = []
        if burst is not None:
            if sample is None:
                misses += 1
                if misses >= 20:
                    if args.headless:
                        raise RuntimeError(message)
                    burst = None
                    status = 'Capture cancelled. Try again with steady tracking.'
            else:
                misses = 0
                burst.append(sample)
                message = f'Hold still   {len(burst)} / {COUNT}'
                if len(burst) == COUNT:
                    saved, previous, used = save_burst(burst, args.out, side)
                    status = f'Saved {saved.name}   /   {used} of {COUNT} frames used'
                    burst = None
                    if args.headless:
                        return
        if job is not None and job.poll() is not None:
            status = 'Generation failed. See terminal for details.'
            if job.returncode == 0 and comparison.exists():
                result = cv.imdecode(np.frombuffer(comparison.read_bytes(), np.uint8), cv.IMREAD_COLOR)
                if result is not None:
                    cv.namedWindow('Generated estimates', cv.WINDOW_NORMAL)
                    cv.resizeWindow('Generated estimates', 1176, round(1176 * result.shape[0] / result.shape[1]))
                    cv.imshow('Generated estimates', result)
                    status = 'Comparison saved. See terminal for path.'
            job = None
        board = panel(frame, sample, previous, side, message, status)
        cv.imshow(TITLE, board)
        key = cv.waitKey(1) & 255
        if key in (27, ord('q')) or cv.getWindowProperty(TITLE, cv.WND_PROP_VISIBLE) < 1:
            return
        if key == ord('e'):
            side = 1-side
            burst = None
            status = 'Switched eye. Last capture is unchanged.'
        if key == 32 and burst is None:
            burst, misses = [], 0
        if key == ord('g'):
            if job is not None:
                status = 'Generation still running.'
            elif not saved or burst is not None:
                status = 'Finish a capture first.'
            elif not args.gpu_python.is_file():
                status = 'GPU environment missing. Use --gpu-python or transfer the flat PNG.'
            else:
                comparison = saved.parent / 'generated' / f'{saved.stem}-42' / 'comparison.png'
                job = subprocess.Popen([str(args.gpu_python.absolute()), str(Path(__file__).with_name('semantic.py')),
                                        str(saved), '--out', str(saved.parent/'generated')])
                status = 'Generating locally. You can keep using the preview.'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--video', type=Path)
    ap.add_argument('--headless', action='store_true', help='Process one burst from --video without a window')
    ap.add_argument('--out', type=Path, default=Path('outputs/live'))
    ap.add_argument('--model', type=Path, default=Path.home()/'.cache/eye-reflection/face-v1.task')
    ap.add_argument('--gpu-python', type=Path, default=Path('.venv/Scripts/python.exe' if sys.platform=='win32' else '.venv/bin/python'))
    args = ap.parse_args()
    if args.headless and not args.video:
        ap.error('--headless requires --video')
    import mediapipe as mp
    vision = mp.tasks.vision
    base = mp.tasks.BaseOptions(model_asset_buffer=model_bytes(args.model), delegate=mp.tasks.BaseOptions.Delegate.CPU)
    options = vision.FaceLandmarkerOptions(base_options=base, running_mode=vision.RunningMode.VIDEO, num_faces=1)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        cap = cv.VideoCapture(str(args.video) if args.video else args.camera)
        try:
            if not cap.isOpened():
                ap.error('Cannot open video or camera. Check permissions or try --camera 1.')
            if not args.video:
                cap.set(cv.CAP_PROP_FRAME_WIDTH, 1920)
                cap.set(cv.CAP_PROP_FRAME_HEIGHT, 1080)
            if not args.headless:
                cv.namedWindow(TITLE, cv.WINDOW_NORMAL)
                cv.resizeWindow(TITLE,1176,560)
            run(args, detector, mp, cap)
        finally:
            cap.release()
            if not args.headless:
                cv.destroyAllWindows()


if __name__ == '__main__':
    main()
