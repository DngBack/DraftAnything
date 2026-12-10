"""Phase 4.1 diagnostic (plan 261126_01 §5.5): what 2D placement did ComponentPlacement learn?

For single characters written by real val writers (their g), report per content token the vertical
centre mu_y (latent rows, 0 = top, height = bottom), its precision, and the horizontal offset of mu_x
from the character centre (in character widths). Grouped by token role: letter / modifier / tone, with
the dot below (U+0323) and upper/lower case separated. Held-out characters are marked.

    python scripts/placement_report.py --ckpt runs/gen_vn_nfda2d_lt/snap_100000.pt --out docs/audit/placement_a2d
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from partscribe.charset import MARK_NAMES, parts  # noqa: E402
from partscribe.content import char_layout  # noqa: E402
from partscribe.datasets import Batcher  # noqa: E402
from partscribe.generator import Config, PartScribe  # noqa: E402
from partscribe.holdout import held_chars  # noqa: E402
from partscribe.runtime import VATR, load_split  # noqa: E402

CHARS = 'eèéẻẽẹêềếểễệaăắằẳẵặâấầẩẫậoơớờởỡợôốồổỗộuưứừửữựyỳýỷỹỵ'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--raw', action='store_true')
    ap.add_argument('--vn-data', default='data/vn')
    ap.add_argument('--vn-manifest', default=str(VATR / 'files/vietnamese/manifest.json'))
    ap.add_argument('--writers', type=int, default=16)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    dev = 'cuda'
    st = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg = Config(**st['meta']['config'])
    assert cfg.align2d and cfg.content == 'nfd'
    m = PartScribe(cfg).to(dev).eval()
    m.load_state_dict(st['model'] if a.raw else st['ema'])
    a.dataset, a.no_holdout = 'vn', False
    ds = load_split(a, 'val')
    bt = Batcher(ds, lambda t: True, n_support=int(st['meta']['args'].get('n_support', 15)),
                 support_width=st['meta'].get('support_width'), seed=0)
    held = set(held_chars('vn'))
    chars = list(CHARS) + [c.upper() for c in CHARS]
    h_lat = 32 // 4
    rows = defaultdict(list)          # key -> [(mu_y, prec, dx_rel)]
    per_char = {}
    with torch.no_grad():
        for w in bt.writers[:a.writers]:
            i = bt.targets[w][0]
            b = bt.collate([i] * len(chars), [bt.support_for(i)] * len(chars))
            c, s, widths = m.condition(chars, b['support'].to(dev), b['support_width'].to(dev))
            centres, ww = char_layout(widths)
            tc = c['token_char']
            kc, kw = torch.gather(centres, 1, tc), torch.gather(ww, 1, tc)
            mu_x, sx, mu_y, prec = m.dit.place(c['tokens'], s['g'], kc, kw, h_lat)
            dxr = ((mu_x - kc) / kw).cpu().numpy()
            mu_y, prec, mask = mu_y.cpu().numpy(), prec.cpu().numpy(), c['token_mask'].cpu().numpy()
            for k, ch in enumerate(chars):
                base, names = parts(ch)
                case = 'upper' if ch.isupper() else 'lower'
                hk = ' (giữ lại)' if ch.lower() in held else ''
                labels = ['letter'] + list(names)
                for slot, lab in enumerate(labels):
                    j = slot                     # one character per text: tokens 0..2
                    if not mask[k, j]:
                        continue
                    v = (float(mu_y[k, j]), float(prec[k, j]), float(dxr[k, j]))
                    rows[(lab, case)].append(v)
                    per_char.setdefault(f'{ch}{hk}', defaultdict(list))[lab].append(v)
    summ = {f'{lab}|{case}': {'n': len(v), 'mu_y': float(np.mean([x[0] for x in v])),
                               'mu_y_sd': float(np.std([x[0] for x in v])),
                               'prec': float(np.mean([x[1] for x in v])), 'dx_rel': float(np.mean([x[2] for x in v]))}
            for (lab, case), v in sorted(rows.items())}
    pc = {ch: {lab: round(float(np.mean([x[0] for x in v])), 2) for lab, v in d.items()} for ch, d in per_char.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f'{a.out}.json').write_text(json.dumps({'ckpt': str(a.ckpt), 'raw': a.raw, 'height_latent_rows': h_lat,
                                                 'by_role': summ, 'per_char_mu_y': pc}, ensure_ascii=False, indent=1))
    lines = [f'# Placement learned by ComponentPlacement ({a.ckpt}, {"raw" if a.raw else "EMA"})', '',
             f'mu_y in latent rows (0 = top, {h_lat} = bottom); precision per row^2; dx = (mu_x - centre) / char width.', '',
             '| Role | Case | n | mu_y ± SD | precision | dx |', '|---|---|---:|---|---:|---:|']
    for k, v in summ.items():
        lab, case = k.split('|')
        lines.append(f"| {lab} | {case} | {v['n']} | {v['mu_y']:.2f} ± {v['mu_y_sd']:.2f} | {v['prec']:.3f} | {v['dx_rel']:+.2f} |")
    lines += ['', '## mu_y per character (letter / marks)', '', '| Char | ' + ' | '.join(['letter'] + MARK_NAMES) + ' |',
              '|---' * (len(MARK_NAMES) + 2) + '|']
    for ch, d in pc.items():
        lines.append(f'| {ch} | ' + ' | '.join(str(d.get(n, '')) for n in ['letter'] + MARK_NAMES) + ' |')
    Path(f'{a.out}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:6 + len(summ)]))


if __name__ == '__main__':
    main()
