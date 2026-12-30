"""Bisect the lambda-vs-direct label extraction discrepancy. Run on server."""
import json
from pathlib import Path

ROOT = Path('/data/egomotion/data/cholect50')

def load_dict(name):
    out = {}
    for line in (ROOT / 'dict' / f'{name}.txt').read_text().splitlines():
        i, n = line.split(maxsplit=1)
        out[int(i)] = n
    return out

verb_dict = load_dict('verb')
vmap = {n: i for n, i in verb_dict.items()}
samples = json.load(open('/data/egomotion/data/raw/cholect50_hf/samples.json'))['samples']
s = samples[0]

print('A) direct:', [c['label'] for c in s['verbs']['classifications']])

gen = (c['label'] for c in s['verbs']['classifications'])
print('B) gen head:', next(gen))

f = 'verbs'
out1 = [v for v in (c['label'] for c in s[f]['classifications'])]
print('C) comp with s[f]:', out1)

cond = s.get(f)
print('D) s.get(f) truthy:', bool(cond), '| type:', type(cond).__name__)

lam = lambda f: [v for v in (c['label'] for c in s[f]['classifications'])] if s.get(f) else []
print('E) lambda result:', lam('verbs'))

# and the vmap check on the direct labels
labels = [c['label'] for c in s['verbs']['classifications']]
print('F) labels in vmap:', [l in vmap for l in labels], '| vmap keys:', sorted(vmap))
