"""Offline tests for the webcam loop without opening a camera or GPU."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from restoration import live


def landmarks():
    pts = np.zeros((478, 2), np.float32)
    for start, upper, lower, x in [(468,159,145,100), (473,386,374,220)]:
        pts[start:start+5] = [(x,100),(x+20,100),(x,120),(x-20,100),(x,80)]
        pts[upper], pts[lower] = (x,86), (x,114)
    return pts


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(17).integers(0,240,(240,320,3),dtype=np.uint8)

    def test_blink_and_glare(self):
        pts = landmarks()
        pts[159] = pts[145]
        self.assertIsNone(live.extract(self.frame, pts, 0)[0])
        self.assertIsNotNone(live.extract(self.frame, pts, 1)[0])
        self.assertIsNone(live.extract(np.full_like(self.frame, 255), pts, 1)[0])

    def test_registration(self):
        best, _ = live.extract(self.frame, landmarks(), 0)
        shifted = np.roll(best.flat, (5,-7), axis=(0,1))
        other = live.Sample(best.center, best.radius, best.eye, shifted, .8*best.score)
        bad = live.Sample(best.center, best.radius, best.eye, np.zeros_like(shifted), .7*best.score)
        ref, out, used = live.fuse([bad, other, best])
        self.assertIs(ref, best)
        self.assertEqual(used, 2)
        np.testing.assert_array_equal(out[10:-10,10:-10], best.flat[10:-10,10:-10])

    def test_camera_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(out=Path(tmp), headless=False, gpu_python=Path(live.sys.executable))
            face = [SimpleNamespace(x=x/320, y=y/240) for x,y in landmarks()]
            detector, cap, mp = Mock(), Mock(), Mock()
            detector.detect_for_video.return_value.face_landmarks = [face]
            cap.read.return_value = True, self.frame
            keys = [ord('e'),32] + [-1]*live.COUNT + [ord('g'),ord('q')]
            with patch.object(cv,'imshow'), patch.object(cv,'waitKey',side_effect=keys), \
                 patch.object(cv,'getWindowProperty',return_value=1), patch.object(live.subprocess,'Popen') as launch:
                live.run(args, detector, mp, cap)
            path = next(args.out.glob('*/eye-*-flat.png'))
            self.assertEqual(cv.imread(str(path)).shape, (256,256,3))
            self.assertIn('image-right', (path.parent/'capture.json').read_text())
            self.assertIn(str(path), launch.call_args.args[0])
            self.assertNotIn('--vision', launch.call_args.args[0])
