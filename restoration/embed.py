"""Embed exported network weights in the standalone viewer, preserving offline use."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
viewer = root / 'Eye reflection demo' / 'Live reflection.html'
layers = json.loads(Path(__file__).with_name('weights.json').read_text())
assert len(layers) == 3
for layer, (c, k, n) in zip(layers, [(1,5,12),(12,3,8),(8,3,1)]):
    assert (layer['k'], layer['channels']) == (k,n)
    assert len(layer['w']) == c*k*k*n and len(layer['b']) == n
s = viewer.read_text()
start = s.index('const restoreWeights=') + len('const restoreWeights=')
end = s.index(';', start)
viewer.write_text(s[:start] + json.dumps(layers, separators=(',', ':'), allow_nan=False) + s[end:])
