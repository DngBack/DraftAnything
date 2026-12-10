"""PartScribe v3 (nfd, 350k, EMA) — standalone inference.

Python API:
    from partscribe_infer import PartScribeInfer
    m = PartScribeInfer()                                         # default weights in ../weights
    style = m.load_style('../reference_styles/vnondb_w007')       # folder, list of paths, or list of PIL images
    words = m.generate_words(['Tiếng', 'Việt'], style, seed=0)    # list[PIL.Image], 32 px high
    line = m.generate('Tiếng Việt rất đẹp', style, seed=0)        # one PIL.Image, words joined

Frozen sampling config (docs/final_v3_350k.json): 50 Euler steps, w_content 3, w_style 1.5, w_mark 0.

CLI:
    python partscribe_infer.py --style ../reference_styles/vnondb_w007 --text "Tiếng Việt" --out out.png
"""
import argparse
import json
import random
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from partscribe.generator import Config, PartScribe  # noqa: E402
from partscribe.vae import VAE, decode_generated  # noqa: E402

DEFAULT_WEIGHTS = HERE.parent / 'weights/partscribe_nfd_v3_350k_ema.pt'
DEFAULT_VAE = HERE.parent / 'weights/vae_vn32.pt'
IMAGE_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
DEFAULTS = dict(steps=50, w_content=3.0, w_style=1.5)


def _as_gray(item):
    if isinstance(item, Image.Image):
        return item.convert('L')
    with Image.open(item) as im:
        return im.convert('L')


def list_style_images(src):
    if isinstance(src, (str, Path)):
        p = Path(src)
        paths = sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT)
        if not paths:
            raise ValueError(f'No images in style folder {p}')
        return paths
    return list(src)


class PartScribeInfer:
    def __init__(self, weights=DEFAULT_WEIGHTS, vae=DEFAULT_VAE, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        st = torch.load(weights, map_location='cpu', weights_only=False)
        assert st.get('format') == 'partscribe-ema-v1', 'expected an exported PartScribe checkpoint'
        self.step, meta = st['step'], st['meta']
        self.model = PartScribe(Config(**st['config']), None).to(self.device).eval()
        self.model.load_state_dict(st['ema'])
        vs = torch.load(vae, map_location='cpu', weights_only=False)
        assert 'latent_std' in vs
        self.vae = VAE(vs['z_ch'])
        self.vae.load_state_dict(vs['model'])
        self.vae = self.vae.to(self.device).eval().requires_grad_(False)
        self.height = int(vs['height'])                      # 32 px
        self.n_support = int(meta['args'].get('n_support', 15))
        self.support_width = int(meta.get('support_width') or 6 * self.height)   # 192 px

    # -- inputs ---------------------------------------------------------------
    def supports(self, text):
        """True if every character of `text` (NFC) is in the model alphabet (space allowed)."""
        return self.model.content.supports(unicodedata.normalize('NFC', text))

    def load_style(self, src, seed=0):
        """Folder / paths / PIL images of ONE writer -> (support (1,15,32,192), support_width (1,15)).

        Images: grayscale, dark ink on light background, one word each. Resized to 32 px height;
        wider than 192 px is squeezed horizontally (never cropped), as in training; converted to
        ink maps (ink = 1, background = 0) and zero-padded. 15 are drawn (repeated if fewer)."""
        items = list_style_images(src)
        rng = random.Random(seed)
        n, H, W = self.n_support, self.height, self.support_width
        chosen = rng.sample(items, n) if len(items) >= n else rng.choices(items, k=n)
        sup, sup_w = torch.zeros(1, n, H, W), torch.zeros(1, n)
        for k, it in enumerate(chosen):
            im = _as_gray(it)
            im = im.resize((max(1, round(im.width * H / im.height)), H), Image.Resampling.BICUBIC)
            if im.width > W:
                im = im.resize((W, H), Image.Resampling.BICUBIC)
            a = np.asarray(im, dtype=np.float32)
            sup[0, k, :, :a.shape[1]] = torch.from_numpy(1.0 - a / 255.0)
            sup_w[0, k] = a.shape[1]
        return sup, sup_w

    # -- generation -----------------------------------------------------------
    @torch.no_grad()
    def generate_words(self, words, style, seed=0, steps=50, w_content=3.0, w_style=1.5, w_mark=0.0):
        """words: list of strings (single words recommended; up to ~40 chars). Batched in one pass.
        Returns list of 32 px-high PIL images (white background, cropped to predicted width)."""
        words = [unicodedata.normalize('NFC', w) for w in words]
        bad = [w for w in words if not w or not self.supports(w)]
        if bad:
            raise ValueError(f'Unsupported text (empty or characters outside the alphabet): {bad!r}')
        sup, sup_w = style
        b = len(words)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        z, lat_w = self.model.sample(words, sup.expand(b, -1, -1, -1).to(self.device),
                                     sup_w.expand(b, -1).to(self.device), self.height, steps, w_content,
                                     w_style, generator=gen, w_mark=w_mark)
        ink, wpx = decode_generated(self.vae, z, lat_w)
        out = []
        for k in range(b):
            a = ink[k, 0, :, :int(wpx[k])].cpu().numpy()
            out.append(Image.fromarray(((1 - a) * 255).round().astype(np.uint8)))
        return out

    def generate(self, text, style, seed=0, word_gap=16, **kw):
        """A line of text: words generated separately (batched) and joined with `word_gap` px."""
        words = unicodedata.normalize('NFC', text).split()
        if not words:
            raise ValueError('empty text')
        return join_words(self.generate_words(words, style, seed, **kw), word_gap)


def join_words(images, gap=16):
    h = max(im.height for im in images)
    line = Image.new('L', (sum(im.width for im in images) + gap * (len(images) - 1), h), 255)
    x = 0
    for im in images:
        line.paste(im, (x, 0)); x += im.width + gap
    return line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--style', type=Path, required=True, help='folder with images of one writer')
    ap.add_argument('--text', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=DEFAULTS['steps'])
    ap.add_argument('--w-content', type=float, default=DEFAULTS['w_content'])
    ap.add_argument('--w-style', type=float, default=DEFAULTS['w_style'])
    ap.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument('--vae', type=Path, default=DEFAULT_VAE)
    ap.add_argument('--device')
    a = ap.parse_args()
    m = PartScribeInfer(a.weights, a.vae, a.device)
    img = m.generate(a.text, m.load_style(a.style, a.seed), a.seed, steps=a.steps, w_content=a.w_content,
                     w_style=a.w_style)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    img.save(a.out)
    a.out.with_suffix('.json').write_text(json.dumps({'model': 'PartScribe nfd v3 350k EMA', 'text': a.text,
                                                      'style': str(a.style), 'seed': a.seed, 'steps': a.steps,
                                                      'w_content': a.w_content, 'w_style': a.w_style},
                                                     ensure_ascii=False))
    print(a.out)


if __name__ == '__main__':
    main()
