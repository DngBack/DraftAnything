"""Qualitative comparison for the paper (protocol v1): VATr++ retrained under the protocol, glyph images and NFD tokens
(100k, training seed 0, EMA, first sample, no selection) on the same validation writers and the same words.

    python scripts/qual_compare.py --out paper/astar/figures/qual_v1.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from partscribe.datasets import Batcher  # noqa: E402
from partscribe.generator import Config, PartScribe  # noqa: E402
from partscribe.runtime import VATR, load_split, load_vae  # noqa: E402
from partscribe.vae import decode_generated  # noqa: E402
from partscribe.vatr_backend import STYLE_W, VATrBackend  # noqa: E402

TEXTS = ['mẹ', 'kẻ', 'nhé', 'kỷ', 'tiễn', 'ngỡ', 'sửa', 'khẳng', 'người']


def ink_to_u8(ink):
    return ((1 - np.clip(ink, 0, 1)) * 255).astype(np.uint8)


def partscribe_row(ckpt, ds, i, a, dev, vae, vstate):
    st = torch.load(ckpt, map_location='cpu', weights_only=False)
    model = PartScribe(Config(**st['meta']['config'])).to(dev).eval()
    model.load_state_dict(st['ema'])
    bt = Batcher(ds, lambda t: True, n_support=int(st['meta']['args'].get('n_support', 15)),
                 support_width=st['meta'].get('support_width'), seed=0)
    b = bt.collate([i] * len(TEXTS), [bt.support_for(i)] * len(TEXTS))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    z, lat_w = model.sample(TEXTS, b['support'].to(dev), b['support_width'].to(dev), vstate['height'],
                            50, a.w_content, 1.5, generator=gen)
    img, wpx = decode_generated(vae, z, lat_w)
    words = [img[j, 0, :, :int(wpx[j])].cpu().numpy() for j in range(len(TEXTS))]
    return words, b['support'][0, 0].numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--vn-data', default='data/vn')
    ap.add_argument('--vn-manifest', default=str(VATR / 'files/vietnamese/manifest.json'))
    ap.add_argument('--n-writers', type=int, default=3)
    ap.add_argument('--w-content', type=float, default=3.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.dataset, a.no_holdout = 'vn', False
    dev = 'cuda'
    ds = load_split(a, 'val')
    vae, vstate = load_vae('runs/vae_vn32/final.pt', dev)
    vatr = VATrBackend('../VATr-pp/runs/protocol_v1_gan/last.pth', dev)
    btv = Batcher(ds, lambda t: True, n_support=vatr.n_support, support_width=STYLE_W, seed=0)
    writers = btv.writers[:a.n_writers]
    rows, labels = [], []
    for w in writers:
        i = btv.targets[w][0]
        bv = btv.collate([i] * len(TEXTS), [btv.support_for(i)] * len(TEXTS))
        vw = [x.clamp(0, 1).numpy() for x in vatr.generate(TEXTS, bv['support'], bv['support_width'])]
        gw, _ = partscribe_row('runs/gen_vn_glyph_lt/snap_100000.pt', ds, i, a, dev, vae, vstate)
        nw, sup = partscribe_row('runs/gen_vn_nfd_lt/snap_100000.pt', ds, i, a, dev, vae, vstate)
        rows += [[sup], vw, gw, nw]
        labels += [f'writer {w}: sample', 'VATr++', 'glyph', 'NFD (ours)']
    colw = [max(rows[q][j].shape[1] for q in range(len(rows)) if q % 4) for j in range(len(TEXTS))]
    gap = 10
    canvas = []
    for k, r in enumerate(rows):
        if k % 4 == 0:   # one style sample of the writer
            s = ink_to_u8(r[0])                  # support tensors hold ink (1 = ink)
            line = np.full((32, sum(colw) + gap * len(colw)), 255, np.uint8)
            line[:, :min(s.shape[1], line.shape[1])] = s[:, :line.shape[1]]
        else:
            parts = [np.pad(ink_to_u8(x), ((0, 0), (0, colw[j] + gap - x.shape[1])), constant_values=255)
                     for j, x in enumerate(r)]
            line = np.concatenate(parts, 1)
        canvas.append(line)
    H = len(canvas)
    fig, axes = plt.subplots(H, 1, figsize=(7.0, 0.42 * H))
    for ax, line, lab in zip(axes, canvas, labels):
        ax.imshow(line, cmap='gray', vmin=0, vmax=255, aspect='equal', interpolation='lanczos')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_ylabel(lab, rotation=0, ha='right', va='center', fontsize=7)
    x = 0
    for j, t in enumerate(TEXTS):
        axes[0].text(x + colw[j] / 2, -8, t, ha='center', va='bottom', fontsize=8)
        x += colw[j] + gap
    fig.subplots_adjust(hspace=0.08, left=0.16, right=0.995, top=0.95, bottom=0.01)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=250)
    print('saved', a.out, 'writers', writers)


if __name__ == '__main__':
    main()
