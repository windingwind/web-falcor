"""A478 scene viewer: data prep (Mac side). Public scenes only.

Builds OUT/data/scenes.json, tonemapped Cycles reference PNGs OUT/data/ref/<slug>-v<i>.png and per-slug GLB symlinks
OUT/scenes/<slug>.glb -> the staged A431 GLBs. Slugs in test_split_exclude.json, atlas cards with a test split and any
path containing test/held-out/private/protected/sealed are skipped (counted only, never listed).
Run with Blender's python (numpy):  python3.11 prep_data.py OUT_DIR
"""
import json
import os
import re
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

R = Path('/Users/wangxiangyu/Research/reports/v2r/2026-12-07-A431-full-compare')
SCENES = Path('/Volumes/xyw/v2r-scratch/a431/scenes')
OUT = Path(sys.argv[1])
BAD = re.compile(r'(^|[/_.\- ])(test|held-?out|private|protected|sealed)([/_.\- ]|$)|scene-assets-protected|scene-assets-test-private', re.I)
W = np.array([0.2126, 0.7152, 0.0722])


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def tonemap(x, white):  # same as a431_score.tonemap
    y = x / max(white, 1e-8)
    return (srgb(y / (1 + y) * 2.0) * 255 + 0.5).astype(np.uint8)


def write_png(path, img):
    h, w, _ = img.shape
    raw = b''.join(b'\x00' + img[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                     + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


excl = set(json.load(open(R / 'ops' / 'test_split_exclude.json'))['slugs'])
atlas = json.load(open(R / 'data' / 'atlas.json'))
cards = {c['folder']: c for c in atlas['cards']}
test_folders = {f for f, c in cards.items() if any('test' in str(s).lower() for s in (c.get('splits') or []))}
units = json.load(open(R / 'ops' / 'plan.json'))['units']
(OUT / 'data' / 'ref').mkdir(parents=True, exist_ok=True)
(OUT / 'scenes').mkdir(parents=True, exist_ok=True)
skipped = 0
scenes = []
for u in units:
    slug = u['slug']
    if slug in excl or u['folder'] in test_folders or BAD.search(slug) or BAD.search(u['folder']) or BAD.search(u['file']):
        skipped += 1
        continue
    glb = SCENES / f'{slug}.glb'
    if not glb.exists() or BAD.search(str(glb.resolve())):
        skipped += 1
        continue
    link = OUT / 'scenes' / f'{slug}.glb'
    if not link.is_symlink():
        link.symlink_to(glb)
    card = cards.get(u['folder'], {})
    views = []
    vdirs = sorted((R / 'data' / 'cycles' / slug).glob('v*/receipt.json'), key=lambda p: int(p.parent.name[1:]))
    sky = None
    for rp in vdirs:
        r = json.load(open(rp))
        c = r['camera']
        sky = sky or r['settings'].get('sky_linear_rgb')
        ref, white = None, None
        npy = rp.parent / 'scene-linear.npy'
        if npy.exists():
            img = np.load(npy).astype(np.float64)[..., :3]
            img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
            lc = img @ W
            white = float(np.percentile(lc, 99.5)) if lc.max() > 0 else 1.0
            name = f'{slug}-v{r["view_index"]}.png'
            out = OUT / 'data' / 'ref' / name
            if not out.exists():
                write_png(out, tonemap(img, white))
            ref = f'data/ref/{name}'
        views.append({'name': f'v{r["view_index"]}', 'choice': c.get('choice'), 'origin': c['origin'], 'target': c['target'],
                      'up': c['up'], 'fov': c['fov'], 'depthRange': c.get('depthRange'), 'ref': ref, 'white': white})
    scenes.append({'id': slug, 'folder': u['folder'], 'kind': u['kind'], 'bytes': glb.stat().st_size, 'glb': f'scenes/{slug}.glb',
                   'category': card.get('category'), 'usable': card.get('usable_for_items'), 'licence': card.get('licence'),
                   'source': card.get('source_url'), 'verdict': card.get('verdict'), 'sky': sky, 'views': views})
scenes.sort(key=lambda s: (s['folder'], s['id']))
(OUT / 'data' / 'scenes.json').write_text(json.dumps({'schema': 'v2r.a478-scene-list/1', 'source': str(R), 'scenes': scenes}, ensure_ascii=False, indent=0))
print(f'{len(scenes)} scenes, {sum(len(s["views"]) for s in scenes)} views; skipped (not listed): {skipped}')
