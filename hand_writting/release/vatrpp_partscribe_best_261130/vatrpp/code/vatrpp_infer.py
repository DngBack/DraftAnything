"""VATr++ (Vietnamese, component176500 + PNL, step 100k) — standalone inference.

Python API:
    from vatrpp_infer import VATrPP
    m = VATrPP()                                   # default weights in ../weights, glyphs in ../assets
    style = m.load_style('../reference_styles/vnondb_w007')   # folder, list of paths, or list of PIL images
    words = m.generate_words(['Tiếng', 'Việt'], style, seed=0)  # list[PIL.Image], 32 px high
    line = m.generate('Tiếng Việt rất đẹp', style, seed=0)       # one PIL.Image, words joined

CLI:
    python vatrpp_infer.py --style ../reference_styles/vnondb_w007 --text "Tiếng Việt" --out out.png
"""
import argparse
import json
import random
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from models.model import Generator  # noqa: E402
from models.OCR_network import strLabelConverter  # noqa: E402

DEFAULT_WEIGHTS = HERE.parent / 'weights/vatrpp_G_step100000.pth'
DEFAULT_GLYPHS = HERE.parent / 'assets/unifont.pickle'
IMAGE_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
HEIGHT, STYLE_WIDTH = 32, 192


def _as_gray(item):
    if isinstance(item, Image.Image):
        return item.convert('L')
    with Image.open(item) as im:
        return im.convert('L')


def list_style_images(src):
    """A folder -> sorted image paths; a list is returned as is."""
    if isinstance(src, (str, Path)):
        p = Path(src)
        paths = sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT)
        if not paths:
            raise ValueError(f'No images in style folder {p}')
        return paths
    return list(src)


class VATrPP:
    def __init__(self, weights=DEFAULT_WEIGHTS, glyphs=DEFAULT_GLYPHS, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        st = torch.load(weights, map_location='cpu', weights_only=False)
        assert st.get('format') == 'vatrpp-generator-v1', 'expected an exported VATr-pp generator'
        self.alphabet, self.step, m = st['alphabet'], st['step'], st['model']
        self.num_examples = m['num_examples']
        cfg = SimpleNamespace(alphabet=self.alphabet, special_alphabet='', device=self.device,
                              glyph_path=str(glyphs), query_input='unifont', vocab_size=len(self.alphabet),
                              resolution=16, add_noise=False, imagenet_weights=False,
                              correct_style_layout=not m['legacy_generator_layout'],
                              query_position=m.get('query_position', not m['legacy_generator_layout']),
                              glyph_encoder=m.get('glyph_encoder', 'linear'))
        for k in ('hidden_dim', 'nheads', 'dim_feedforward', 'enc_layers', 'dec_layers', 'dropout'):
            setattr(cfg, k, m[k])
        self.model = Generator(cfg).to(self.device).eval()
        self.model.load_state_dict(st['G'], strict=True)
        self.converter = strLabelConverter(self.alphabet)

    # -- inputs ---------------------------------------------------------------
    def supports(self, text):
        """True if every character of `text` (NFC) is in the model alphabet."""
        return set(unicodedata.normalize('NFC', text)) <= set(self.alphabet)

    def load_style(self, src, seed=0):
        """Folder / paths / PIL images of ONE writer -> style tensor (1, 15, 32, 192) in [-1, 1].

        Images: grayscale, dark ink on light background, one word each. They are resized to 32 px
        height; wider than 192 px is squeezed to 192; padded with white. 15 are drawn (with
        repetition if fewer are given)."""
        items = list_style_images(src)
        rng = random.Random(seed)
        n = self.num_examples
        chosen = rng.sample(items, n) if len(items) >= n else rng.choices(items, k=n)
        tensors = []
        for it in chosen:
            im = _as_gray(it)
            im = im.resize((max(1, round(im.width * HEIGHT / im.height)), HEIGHT), Image.Resampling.BICUBIC)
            if im.width > STYLE_WIDTH:
                im = im.resize((STYLE_WIDTH, HEIGHT), Image.Resampling.BICUBIC)
            canvas = Image.new('L', (STYLE_WIDTH, HEIGHT), 255)
            canvas.paste(im, (0, 0))
            tensors.append(torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 127.5 - 1))
        return torch.stack(tensors)[None]

    # -- generation -----------------------------------------------------------
    @torch.no_grad()
    def generate_words(self, words, style, seed=0):
        """words: list of single words (no spaces). Returns list of 32 px-high PIL images (white bg)."""
        words = [unicodedata.normalize('NFC', w) for w in words]
        self.converter.encode(words)   # raises on characters outside the alphabet (never drops accents)
        torch.manual_seed(seed)
        memory = self.model.compute_style(style.to(self.device))
        out = []
        for w in words:
            q, _, _ = self.converter.encode([w])
            fake = self.model.generate(memory, q.to(self.device))
            out.append(Image.fromarray(((fake[0, 0].clamp(-1, 1).cpu().numpy() + 1) * 127.5).astype(np.uint8)))
        return out

    def generate(self, text, style, seed=0, word_gap=16):
        """A line of text: words generated separately and joined with `word_gap` px."""
        words = unicodedata.normalize('NFC', text).split()
        if not words:
            raise ValueError('empty text')
        return join_words(self.generate_words(words, style, seed), word_gap)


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
    ap.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument('--device')
    a = ap.parse_args()
    m = VATrPP(a.weights, device=a.device)
    img = m.generate(a.text, m.load_style(a.style, a.seed), a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    img.save(a.out)
    a.out.with_suffix('.json').write_text(json.dumps({'model': 'VATr++ step 100000', 'text': a.text,
                                                      'style': str(a.style), 'seed': a.seed}, ensure_ascii=False))
    print(a.out)


if __name__ == '__main__':
    main()
