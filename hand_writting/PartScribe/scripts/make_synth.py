"""RQ5 (plan 261126_01, Phase 3.1): synthetic word images that contain held-out characters, for OCR augmentation.

Text: word types from the VN TRAIN-split transcripts (VATr-pp files/vietnamese/corpus.txt = train + HAT labels;
never val/test) that contain a held-out character (protocol v1, either case). Each image draws one type
uniformly, so rare and frequent words get the same share.

Source
  * gen  : a PartScribe checkpoint; style = one random TRAIN writer per image (15 support words of that
           writer, holdout-filtered), EMA weights unless --raw.
  * vatr : a VATr++ GAN checkpoint (../VATr-pp), same supports policy.
  * font : printed rendering with a random train-split font of the glyph bank (cheap augmentation baseline).

Output npz: imgs (32, total_w) uint8 white background (as train.h5), seek, lens, texts (json), meta (json).

    python scripts/make_synth.py --source gen --ckpt runs/gen_vn_nfd_lt/snap_100000.pt --n 20000 --out runs/synth/nfd.npz
    python scripts/make_synth.py --source font --n 20000 --out runs/synth/font.npz
"""
import argparse
import json
import random
import sys
import unicodedata as ud
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from partscribe.charset import ALPHABET  # noqa: E402
from partscribe.holdout import held_chars  # noqa: E402
from partscribe.runtime import VATR  # noqa: E402

H = 32


def lexicon(corpus, max_len=20):
    held = set(held_chars('vn')) | {c.upper() for c in held_chars('vn')}
    ok = set(ALPHABET)
    words = {ud.normalize('NFC', w) for w in Path(corpus).read_text(encoding='utf-8').split()}
    return sorted(w for w in words if len(w) <= max_len and not held.isdisjoint(w) and set(w) <= ok)


def render_font(text, font_path, size=64):
    font = ImageFont.truetype(str(font_path), size)
    asc, desc = font.getmetrics()
    top = int(asc * 0.35)                       # room for stacked marks above the cap height
    w = int(font.getlength(text)) + size
    im = Image.new('L', (w, asc + desc + top), 255)
    ImageDraw.Draw(im).text((size // 4, top), text, font=font, fill=0)
    a = np.asarray(im)
    cols = np.where((a < 128).any(0))[0]
    if len(cols) == 0:
        return None
    a = a[:, max(cols[0] - 4, 0):cols[-1] + 5]
    nw = max(8, int(round(a.shape[1] * H / a.shape[0])))
    return np.asarray(Image.fromarray(a).resize((nw, H), Image.BICUBIC))


def vatr_images(a, texts):
    """VATr++ GAN checkpoint (plan 01 Phase 2.3): same texts, random TRAIN writers' 15 supports (holdout-filtered)."""
    from partscribe.datasets import Batcher
    from partscribe.runtime import load_split
    from partscribe.vatr_backend import STYLE_W, VATrBackend
    vatr = VATrBackend(a.ckpt, 'cuda')
    a.dataset, a.no_holdout = 'vn', False
    ds = load_split(a, 'train')
    bt = Batcher(ds, lambda t: True, n_support=vatr.n_support, support_width=STYLE_W, seed=a.seed)
    rng = random.Random(a.seed)
    out, writers = [], []
    for k in range(0, len(texts), a.bs):
        chunk = texts[k:k + a.bs]
        ws = [rng.choice(bt.writers) for _ in chunk]
        idx = [rng.choice(bt.targets[w]) for w in ws]
        b = bt.collate(idx, [bt.support_for(i) for i in idx])
        for ink in vatr.generate(chunk, b['support'], b['support_width']):
            out.append(((1 - ink.clamp(0, 1).numpy()) * 255).round().astype(np.uint8))
        writers += ws
        if (k // a.bs) % 20 == 0:
            print(f'{k + len(chunk)}/{len(texts)}', flush=True)
    return out, writers


def gen_images(a, texts):
    from partscribe.datasets import Batcher
    from partscribe.generator import Config, PartScribe
    from partscribe.runtime import load_split, load_vae
    from partscribe.vae import decode_generated
    dev = 'cuda'
    st = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg = Config(**st['meta']['config'])
    model = PartScribe(cfg).to(dev).eval()
    model.load_state_dict(st['model'] if a.raw else st['ema'])
    vae, vstate = load_vae(a.vae, dev)
    a.dataset, a.no_holdout = 'vn', False
    ds = load_split(a, 'train')
    batcher = Batcher(ds, lambda t: True, n_support=int(st['meta']['args'].get('n_support', 15)),
                      support_width=st['meta'].get('support_width'), seed=a.seed)
    rng = random.Random(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    out, writers = [], []
    for k in range(0, len(texts), a.bs):
        chunk = texts[k:k + a.bs]
        ws = [rng.choice(batcher.writers) for _ in chunk]
        idx = [rng.choice(batcher.targets[w]) for w in ws]
        b = batcher.collate(idx, [batcher.support_for(i) for i in idx])
        z, lat_w = model.sample(chunk, b['support'].to(dev), b['support_width'].to(dev), vstate['height'],
                                a.steps, a.w_content, a.w_style, generator=gen)
        img, wpx = decode_generated(vae, z, lat_w)
        for j in range(len(chunk)):
            ink = img[j, 0, :, :int(wpx[j])].cpu().numpy()
            out.append(((1 - ink) * 255).round().astype(np.uint8))
        writers += ws
        if (k // a.bs) % 20 == 0:
            print(f'{k + len(chunk)}/{len(texts)}', flush=True)
    return out, writers


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', choices=['gen', 'font', 'vatr'], required=True)
    ap.add_argument('--ckpt', type=Path)
    ap.add_argument('--raw', action='store_true')
    ap.add_argument('--vae', default='runs/vae_vn32/final.pt')
    ap.add_argument('--vn-data', default='data/vn')
    ap.add_argument('--vn-manifest', default=str(VATR / 'files/vietnamese/manifest.json'))
    ap.add_argument('--corpus', default=str(VATR / 'files/vietnamese/corpus.txt'))
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--w-content', type=float, default=3.0)
    ap.add_argument('--w-style', type=float, default=1.5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    lex = lexicon(a.corpus)
    rng = random.Random(a.seed)
    texts = [rng.choice(lex) for _ in range(a.n)]
    if a.source == 'gen':
        imgs, writers = gen_images(a, texts)
    elif a.source == 'vatr':
        imgs, writers = vatr_images(a, texts)
    else:
        from partscribe.fonts import load_glyph_bank
        _, _, fonts = load_glyph_bank('data/glyphs_v1.npz')
        files = [Path('data/fonts') / f['file'] for f in fonts if f['split'] == 'train']
        imgs, writers, keep = [], [], []
        for t in texts:
            im = None
            while im is None:
                f = rng.choice(files)
                try:
                    im = render_font(t, f)
                except OSError:
                    im = None
            imgs.append(im)
            writers.append(str(f.name))
    lens = np.array([im.shape[1] for im in imgs])
    seek = np.concatenate([[0], np.cumsum(lens)[:-1]])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: str(v) for k, v in vars(a).items()}
    meta.update(n_lexicon=len(lex))
    np.savez(a.out, imgs=np.concatenate(imgs, 1), seek=seek, lens=lens,
             texts=json.dumps(texts, ensure_ascii=False), writers=json.dumps(writers), meta=json.dumps(meta))
    print(f'saved {a.out}: {len(imgs)} images, lexicon {len(lex)} types')


if __name__ == '__main__':
    main()
