"""VATr++ (Vietnamese native checkpoint, ../VATr-pp) behind the PartScribe evaluation interface.

Used by scripts/eval_holdout.py --backend vatr (plan 261126_01, Phase 2.3) so VATr++ is scored on exactly the
same targets, writers, supports, OCR and pair_ok rule as PartScribe. VATr++'s generator is deterministic
given the style memory, so the mark-stripped twin of a word uses the same memory: the only change is the text.
"""
import sys
from pathlib import Path
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F

from .runtime import VATR

STYLE_W = 192          # VATr++ support canvas (32 x 192, white padded)


def _import_vatr():
    if str(VATR) not in sys.path:
        sys.path.insert(0, str(VATR))
    from data.vietnamese import load_manifest
    from models.model import Generator
    from models.OCR_network import strLabelConverter
    from train_vietnamese import model_args
    return load_manifest, Generator, strLabelConverter, model_args


class VATrBackend:
    def __init__(self, ckpt, device='cuda'):
        load_manifest, Generator, strLabelConverter, model_args = _import_vatr()
        st = torch.load(ckpt, map_location='cpu', weights_only=False)
        assert st.get('stage') == 'gan', 'expected a VATr++ GAN checkpoint'
        mpath = Path(st['config']['manifest'])
        man = load_manifest(mpath if mpath.is_absolute() else VATR / mpath, verify_sources=False)
        assert man['alphabet'] == st['alphabet']
        legacy = st['config']['legacy_generator_layout']
        cfg = model_args(man, device, not legacy)
        cfg.correct_style_layout = not legacy
        self.G = Generator(cfg).to(device).eval()
        self.G.load_state_dict(st['model']['G'], strict=True)
        self.conv = strLabelConverter(st['alphabet'])
        self.alphabet = set(st['alphabet'])
        self.n_support = int(st['config']['num_examples'])
        self.step = st['step']
        self.device = device

    def supports(self, text):
        return all(c in self.alphabet for c in unicodedata.normalize('NFC', text))

    @torch.no_grad()
    def generate(self, texts, support_ink, support_w):
        """texts: list[str]; support_ink: (B, n, 32, W) ink in [0, 1] (1 = ink); returns list of (32, w) ink tensors."""
        out = []
        for t, sup in zip(texts, support_ink):
            s = sup[:self.n_support, :, :STYLE_W]
            if s.shape[-1] < STYLE_W:
                s = F.pad(s, (0, STYLE_W - s.shape[-1]))
            style = (1 - s) * 2 - 1                                  # white = 1, as data.vietnamese.to_tensor
            memory = self.G.compute_style(style[None].to(self.device))
            q, _, _ = self.conv.encode([unicodedata.normalize('NFC', t)])
            fake = self.G.generate(memory, q.to(self.device))
            out.append(((1 - fake[0, 0].clamp(-1, 1)) / 2).float().cpu())
        return out
