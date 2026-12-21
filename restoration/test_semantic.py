"""Offline checks. Run python -m unittest restoration.test_semantic from the repo root."""
import base64
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from restoration import semantic


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.source = Image.new('RGB', (512, 512), 'brown')
        self.restored = Image.new('RGB', (512, 512), 'yellow')
        self.options = SimpleNamespace(seed=42, steps=32, control=.85)

    def test_vision_payload(self):
        sdk = Mock()
        create = sdk.OpenAI.return_value.responses.create
        create.return_value.output_text = ' a brown table '
        with patch.dict('sys.modules', {'openai': sdk}):
            self.assertEqual(semantic.describe(self.source, 'vision-test'), 'a brown table')
        fields = create.call_args.kwargs
        self.assertFalse(fields['store'])
        url = fields['input'][0]['content'][1]['image_url']
        image = Image.open(io.BytesIO(base64.b64decode(url.split(',')[1])))
        self.assertEqual(image.tobytes(), self.source.tobytes())

    def test_same_seed_original_guide_and_restored_start(self):
        pipe = Mock(return_value=SimpleNamespace(nsfw_content_detected=None, images=[self.source]))
        with tempfile.TemporaryDirectory() as tmp:
            semantic.generate(pipe, self.source, self.restored, 'scene', self.options, Path(tmp))
            with Image.open(Path(tmp) / 'comparison.png') as board:
                self.assertEqual(board.size, (2048, 548))
        self.assertEqual([call.kwargs['strength'] for call in pipe.call_args_list], [.38, .62])
        for call in pipe.call_args_list:
            self.assertIs(call.kwargs['image'], self.restored)
            self.assertIs(call.kwargs['control_image'], self.source)
            self.assertEqual(call.kwargs['generator'].initial_seed(), 42)

    def test_reject_unexpected_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'invalid.pth'
            path.write_bytes(b'wrong checkpoint')
            with self.assertRaises(ValueError):
                semantic.restore(self.source, path, 'cpu')


if __name__ == '__main__':
    unittest.main()
