"""CONSTANT (Le et al., WACV 2026; public ViHTGen checkpoint) behind the PartScribe evaluation interface.

REFERENCE ONLY (plan 261126_01, user decision 28/11/2026): the public checkpoint was trained on ViHTGen with its authors'
split, so it has seen the held-out characters and possibly some of our validation writers (19 of the 30 are ViHTGen).
It is not a protocol comparison, like the non-protocol VATr++ 250k reference.

CONSTANT is one-shot at 64 px: the first support image of the writer (32 px in our data, upsampled to 64 px, RGB,
white background, right-padded to MAX_WIDTH as in the authors' CLI) is the reference. Outputs (64 px RGB in [0, 1],
cropped by the model to 32 px per character) are converted to ink and resized to 32 px height. Noise is re-seeded per
call so a word and its mark-stripped twin (same length) share the initial noise.
"""
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2] / 'external' / 'CONSTANT'


class ConstantBackend:
    def __init__(self, ckpt=None, device='cuda', seed=0):
        for p in (ROOT, ROOT / 'src'):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from omegaconf import OmegaConf
        from helpers import get_obj_from_str
        from src.data.constant import CHAR_WIDTH, FIXED_HEIGHT
        from src.data.tokenizer import Char_Tokenizer
        cfg = OmegaConf.load(str(ROOT / 'configs/constant_ViHTGen.yaml'))
        vae_dir = ROOT / 'pretrained/vae'
        if not (vae_dir / 'vae/config.json').exists():      # first use: download SD-1.5 VAE (lands in vae/vae/)
            from helpers import resolve_pretrained_path
            resolve_pretrained_path({**cfg.vae.pretrained_path, 'cache_dir': str(vae_dir)})
        cfg.vae.pretrained_path.cache_dir = str(vae_dir / 'vae')
        cfg.style_extractor.params.pretrained_path.cache_dir = str(ROOT / 'pretrained/inception_v3')
        self.tok = Char_Tokenizer(max_length=None, dset_name='vi')
        if self.tok.vocab.endswith('\n'):   # vocab/vi.txt ends with a newline that the checkpoint (162 chars + PAD) lacks
            v = self.tok.vocab.rstrip('\n')
            self.tok.vocab, self.tok.str2idx = v, {c: i for i, c in enumerate(v)}
            self.tok.idx2str = {i: c for c, i in self.tok.str2idx.items()}
            self.tok.special_chars = {'PAD_TOKEN': len(v)}
            self.tok.vocab_size = len(v) + 1
        if not hasattr(cfg.text_encoder.params, 'input_size'):
            cfg.text_encoder.params.input_size = self.tok.vocab_size
        self.pipe = get_obj_from_str(cfg.pipeline.target)(
            vae_config=cfg.vae.pretrained_path, diffusion_config=cfg.diffusion,
            style_extractor_config=cfg.style_extractor, text_encoder_config=cfg.text_encoder)
        self.pipe.load_state_dict(str(ckpt or ROOT / 'ckpt/ViHTGen/ckpt.pth'))
        self.pipe.eval()               # custom eval() returns None
        self.pipe.to(device)
        self.device, self.seed, self.calls = device, seed, 0
        self.char_w, self.height, self.max_w = CHAR_WIDTH, FIXED_HEIGHT, int(cfg.MAX_WIDTH)
        self.n_support, self.step = 1, 'public-ViHTGen'

    def supports(self, text):
        return all(c in self.tok.str2idx for c in unicodedata.normalize('NFC', text))

    def _reference(self, ink, w):
        """ink (32, W) in [0, 1] (1 = ink) -> (3, 64, MAX_WIDTH) white-background RGB in [0, 1]."""
        im = 1 - ink[:, :max(int(w), 8)].float()
        nw = int(round(im.shape[1] * self.height / im.shape[0]))
        nw += (self.char_w - nw % self.char_w) % self.char_w
        im = F.interpolate(im[None, None], size=(self.height, nw), mode='bilinear', align_corners=False)[0, 0]
        if nw > self.max_w:
            im = F.interpolate(im[None, None], size=(self.height, self.max_w), mode='bilinear', align_corners=False)[0, 0]
        else:
            im = F.pad(im, (0, self.max_w - nw), value=1.0)
        return im.clamp(0, 1)[None].repeat(3, 1, 1)

    @torch.no_grad()
    def generate(self, texts, support_ink, support_w):
        """texts: list[str]; support_ink: (B, n, 32, W); returns list of (32, w) ink tensors."""
        texts = [unicodedata.normalize('NFC', t) for t in texts]
        L = max(len(t) for t in texts)
        pad = self.tok.special_chars['PAD_TOKEN']
        lab = torch.full((len(texts), L), pad, dtype=torch.long)
        for j, t in enumerate(texts):
            lab[j, :len(t)] = torch.tensor(self.tok.encode(t))
        lens = [len(t) * self.char_w for t in texts]
        refs = torch.stack([self._reference(support_ink[j, 0], support_w[j, 0]) for j in range(len(texts))])
        torch.manual_seed(self.seed * 100003 + self.calls // 2)   # word and its twin: consecutive calls, same noise
        self.calls += 1
        shape = (self.pipe._diffusion.img_size, int(L * self.char_w // self.pipe._diffusion.down_sample))
        imgs = self.pipe.sampling(shape, lens, lab.to(self.device), refs.to(self.device), log_progress=False)
        out = []
        for im in imgs:
            g = im.float().mean(0)                                   # (64, w) gray, white = 1
            ink = (1 - g).clamp(0, 1)
            nw = max(8, int(round(ink.shape[1] * 32 / ink.shape[0])))
            ink = F.interpolate(ink[None, None], size=(32, nw), mode='bilinear', align_corners=False)[0, 0]
            cols = np.nonzero((ink > 0.35).any(0).cpu().numpy())[0]
            if len(cols):
                ink = ink[:, max(cols[0] - 2, 0):cols[-1] + 3]
            out.append(ink.cpu())
        return out
