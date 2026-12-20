"""Stress-test the existing matcher on downsampled, already flattened Capture 1 views."""
import argparse
import json
from pathlib import Path

import cv2 as cv

from fuse_reflections import register


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Project data directory')
    args = parser.parse_args()
    root = args.data / 'joint_dl/Joint'
    records = json.loads((root / 'capture_1_joint/joint_branch.json').read_text())['frames']
    images = {}
    for name, record in records.items():
        path = root / 'capture_1_both' / name / record['branch'] / 'view_forward.png'
        images[name] = cv.imread(str(path))
        if images[name] is None:
            raise FileNotFoundError(path)
    reference = 'DSC00191-Enhanced-NR'
    print('Grid width,accepted candidates,total candidates')
    for size in (512, 128, 80, 48, 32, 24, 16):
        cv.setRNGSeed(7)
        views = {}
        for name, image in images.items():
            small = cv.resize(image, (size, size), interpolation=cv.INTER_AREA)
            views[name] = cv.resize(small, (512, 512), interpolation=cv.INTER_LINEAR)
        accepted = 0
        for name in sorted(views):
            if name == reference:
                continue
            result = register(views[reference], views[name])
            if result is not None and (result[1] > .1).mean() >= .09:
                accepted += 1
        print(f'{size},{accepted},{len(views) - 1}')


if __name__ == '__main__':
    main()
