"""Phase 1.2 (plan 261126_01): does the VAE keep rare diacritics? Prerequisite of component-level alignment:
no alignment can restore a mark the VAE already loses at encoding.

On real val words (full val: held-out characters included; the VAE was trained on the holdout-filtered train):
  1. reconstruct with the posterior mean (encode -> decode), exactly as the generator's targets are built;
  2. LocalOCR on real vs reconstruction; per character class, accuracy at the aligned positions:
     heldout (C1/C2/C3), dot_below, other marks, plain letters; plus per held-out character;
  3. mark-pixel retention: pixels of small connected ink components (marks, dots: the Batcher mark-map rule)
     that stay ink (> 0.5) after reconstruction, vs the same for the word body.
The VAE is the bound: if recon accuracy on a class is far below real, the generator cannot do better.

    python scripts/audit_vae_marks.py --out docs/audit/vae_marks_v1.json
"""
import argparse
import json
import sys
import unicodedata as ud
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from partscribe.charset import parts  # noqa: E402
from partscribe.datasets import load_vn, to_ink  # noqa: E402
from partscribe.evaluator import Codec, align, load_ocr  # noqa: E402
from partscribe.holdout import held_chars  # noqa: E402
from partscribe.runtime import VATR, load_vae  # noqa: E402
from partscribe.vae import FACTOR  # noqa: E402


def char_class(c, held):
    if c in held:
        return 'heldout'
    if not c.isalpha():
        return None
    marks = parts(c)[1] if c not in 'đĐ' else []
    if 'dot_below' in marks:
        return 'dot_below'
    return 'other_marks' if marks else 'plain'


def small_components(ink):
    from scipy import ndimage
    h = ink.shape[0]
    lab, n = ndimage.label(ink > 0.5, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros_like(ink, bool)
    objs = ndimage.find_objects(lab)
    area = np.bincount(lab.ravel())[1:]
    small = [k + 1 for k, (o, a) in enumerate(zip(objs, area)) if a <= 0.025 * h * h and (o[0].stop - o[0].start) <= 0.3 * h]
    return np.isin(lab, small)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--vae', default='runs/vae_vn32/final.pt')
    ap.add_argument('--ocr', default='runs/eval_ocr_vn_local/best.pt')
    ap.add_argument('--vn-data', default='data/vn')
    ap.add_argument('--vn-manifest', default=str(VATR / 'files/vietnamese/manifest.json'))
    ap.add_argument('--max-width', type=int, default=512)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    dev = 'cuda'
    ds = load_vn(a.vn_manifest, a.vn_data, 'val', apply_holdout=False)
    vae, _ = load_vae(a.vae, dev)
    ocr, codec = load_ocr(a.ocr, dev), Codec()
    held = held_chars('vn')
    idx = [i for i in range(len(ds)) if ds.widths[i] <= a.max_width and 0 < len(ds.texts[i])
           and all(c in codec.index for c in ds.texts[i])]
    acc = defaultdict(lambda: np.zeros(3))      # class -> [n, real_ok, recon_ok]
    pix = defaultdict(lambda: np.zeros(4))      # group -> [mark_px, mark_kept, body_px, body_kept]
    l1 = []
    for k in range(0, len(idx), a.bs):
        chunk = idx[k:k + a.bs]
        ims = [to_ink(ds.image(i)) for i in chunk]
        W = int(np.ceil(max(im.shape[1] for im in ims) / 8) * 8)
        x = torch.zeros(len(chunk), 1, ds.height, W)
        for j, im in enumerate(ims):
            x[j, 0, :, :im.shape[1]] = im
        x = x.to(dev)
        with torch.no_grad():
            rec = vae.decode(vae.encode(x)[0]).float().clamp(0, 1)
            m = (torch.arange(W, device=dev)[None] < torch.tensor([im.shape[1] for im in ims], device=dev)[:, None])
            rec = rec * m[:, None, None]
            with torch.autocast('cuda', torch.bfloat16):
                hr = codec.decode(ocr(x).float())
                hc = codec.decode(ocr(rec).float())
        rec = rec.cpu().numpy()[:, 0]
        for j, i in enumerate(chunk):
            t = ds.texts[i]
            ar, ac = align(t, hr[j])[0], align(t, hc[j])[0]
            for c, r_, c_ in zip(t, ar, ac):
                cl = char_class(c, held)
                if cl is None:
                    continue
                for key in (cl, f'char:{c}' if c in held else None):
                    if key:
                        acc[key] += [1, r_ == c, c_ == c]
            real = ims[j].numpy()
            w = real.shape[1]
            rc = rec[j, :, :w]
            l1.append(float(np.abs(rc - real).mean()))
            sm = small_components(real)
            ink = real > 0.5
            body = ink & ~sm
            grp = 'heldout_word' if set(t) & held else ('dot_below_word' if any(char_class(c, held) == 'dot_below' for c in t)
                                                        else 'other_word')
            for g in (grp, 'all'):
                pix[g] += [sm.sum(), (sm & (rc > 0.5)).sum(), body.sum(), (body & (rc > 0.5)).sum()]
        print(f'{k + len(chunk)}/{len(idx)}', flush=True)
    res = {'vae': a.vae, 'ocr': a.ocr, 'n_words': len(idx), 'l1_mean': float(np.mean(l1)),
           'ocr_accuracy': {k: {'n': int(v[0]), 'real': v[1] / v[0], 'recon': v[2] / v[0], 'drop': (v[1] - v[2]) / v[0]}
                            for k, v in sorted(acc.items())},
           'pixel_retention': {g: {'mark_px': int(v[0]), 'mark_kept': v[1] / max(v[0], 1),
                                   'body_px': int(v[2]), 'body_kept': v[3] / max(v[2], 1)} for g, v in pix.items()}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k] for k in ('n_words', 'l1_mean', 'pixel_retention')}, ensure_ascii=False, indent=1))
    for k, v in res['ocr_accuracy'].items():
        print(f"{k:14s} n={v['n']:6d} real={v['real']:.3f} recon={v['recon']:.3f} drop={v['drop']:+.3f}")


if __name__ == '__main__':
    main()
