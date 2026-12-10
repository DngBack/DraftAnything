"""Smoke test + example sheets. Run from anywhere:

    python -I tools/selftest.py [--device cuda]

1. Checks that PartScribe style preprocessing equals the training collate for the packaged
   reference images (to_ink(fit_width(img, 192)), zero padding).
2. Generates the same texts for every reference style with both models and writes
   examples/compare_<text-id>.png (rows: style | VATr++ | PartScribe) and examples/examples.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'vatrpp/code'))
sys.path.insert(0, str(PKG / 'partscribe/code'))
from vatrpp_infer import VATrPP  # noqa: E402
from partscribe_infer import PartScribeInfer  # noqa: E402

TEXTS = {'line': 'Tiếng Việt rất đẹp', 'name': 'NGUYỄN THỊ HƯỜNG', 'mixed': 'Hà Nội 2026'}


def label(text, w, h=32):
    im = Image.new('L', (w, h), 255)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 14)
    except OSError:
        font = ImageFont.load_default()
    ImageDraw.Draw(im).text((4, 8), text, fill=0, font=font)
    return im


def check_preprocessing(ps):
    root = PKG / 'partscribe/reference_styles'
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(d.glob('*.png'))
        sup, sw = ps.load_style(d, seed=0)
        import random
        chosen = random.Random(0).sample(files, ps.n_support)
        for k, f in enumerate(chosen):
            a = np.asarray(Image.open(f).convert('L'), dtype=np.float32)
            assert a.shape[0] == 32 and a.shape[1] <= 192
            ref = 1.0 - a / 255.0
            assert int(sw[0, k]) == a.shape[1]
            assert torch.equal(sup[0, k, :, :a.shape[1]], torch.from_numpy(ref)), f
            assert sup[0, k, :, a.shape[1]:].abs().max() == 0
    print('preprocessing: OK (matches training collate for all reference images)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    vt = VATrPP(device=a.device)
    ps = PartScribeInfer(device=a.device)
    print(f'models loaded on {vt.device} in {time.time() - t0:.1f}s')
    check_preprocessing(ps)
    out = PKG / 'examples'
    out.mkdir(exist_ok=True)
    styles = json.loads((PKG / 'vatrpp/reference_styles/index.json').read_text())['styles']
    timing = {'vatrpp': 0.0, 'partscribe': 0.0}
    for tid, text in TEXTS.items():
        rows = []
        for s in styles:
            sid = s['style_id']
            ref = Image.open(PKG / 'vatrpp/reference_styles' / sid / '00.png').convert('L')
            t = time.time(); v = vt.generate(text, vt.load_style(PKG / 'vatrpp/reference_styles' / sid, a.seed), a.seed)
            timing['vatrpp'] += time.time() - t
            t = time.time(); p = ps.generate(text, ps.load_style(PKG / 'partscribe/reference_styles' / sid, a.seed), a.seed)
            timing['partscribe'] += time.time() - t
            rows.append((sid, ref, v, p))
        W = [140, max(r[1].width for r in rows), max(r[2].width for r in rows), max(r[3].width for r in rows)]
        W = [w + 20 for w in W]
        sheet = Image.new('L', (sum(W), 32 * (len(rows) + 1) + 4 * len(rows)), 255)
        x = 0
        for head, w in zip(['style', 'reference', 'VATr++ 100k', 'PartScribe v3 350k'], W):
            sheet.paste(label(head, w), (x, 0)); x += w
        for i, (sid, ref, v, p) in enumerate(rows):
            y = 36 + i * 36
            x = 0
            for im, w in zip([label(sid, W[0]), ref, v, p], W):
                sheet.paste(im, (x, y)); x += w
        sheet.save(out / f'compare_{tid}.png')
    n = len(TEXTS) * len(styles)
    info = {'texts': TEXTS, 'styles': [s['style_id'] for s in styles], 'seed': a.seed, 'device': str(vt.device),
            'mean_seconds_per_line': {k: round(v / n, 3) for k, v in timing.items()}}
    (out / 'examples.json').write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
