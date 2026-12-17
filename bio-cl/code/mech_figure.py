"""Mechanism figure: (a) decodability of the requested version by layer, (b) logit-lens preference.
Run from bio-cl:  python code/mech_figure.py qwen3_4b
Reads results/mech/steer_<tag>_both.{json,log} and results/mech/lens_<tag>.json; writes neurips/figs/mech_<tag>.pdf.
"""
import ast
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'


def auc_by_layer(tag):
    j = Path(f'results/mech/steer_{tag}_both.json')
    if j.exists():
        return {int(k): v for k, v in json.loads(j.read_text())['probe_auc'].items()}
    for line in Path(f'results/mech/steer_{tag}_both.log').read_text().splitlines():
        if line.startswith('probe AUC by layer'):
            return ast.literal_eval(line.split('layer', 1)[1].strip())
    raise SystemExit('no AUC found')


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis='y', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main(tag):
    auc = auc_by_layer(tag)
    lens = json.loads(Path(f'results/mech/lens_{tag}.json').read_text())['summary']
    L = len(auc)
    xs = list(range(L))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), constrained_layout=True)
    a, b = axes
    a.plot(xs, [auc[i] for i in xs], color=BLUE, linewidth=2)
    a.axhline(0.5, color=INK2, linewidth=0.8, linestyle=':')
    a.set_ylim(0.45, 1.0)
    a.set_xlabel('Layer', fontsize=8, color=INK)
    a.set_ylabel('AUC, historical vs current', fontsize=8, color=INK)
    a.set_title('(a) Requested version is decodable mid-network', fontsize=8.5, color=INK, loc='left')
    peak = max(auc, key=auc.get)
    a.annotate(f'peak {auc[peak]:.2f} (layer {peak})', xy=(peak, auc[peak]), xytext=(peak - 15, auc[peak] - 0.04),
               fontsize=7.5, color=INK, arrowprops=dict(arrowstyle='-', color=INK2, linewidth=0.6))
    for v, col in (('current', BLUE), ('historical', ORANGE)):
        ys = [100 * y for y in lens[v]['frac_old']]
        b.plot(xs, ys, color=col, linewidth=2)
        b.text(L - 0.5, ys[-1], f' {v}', color=INK, fontsize=7.5, va='center')
    b.axhline(50, color=INK2, linewidth=0.8, linestyle=':')
    b.set_ylim(0, 100)
    b.set_xlim(0, L + 6)
    b.set_xlabel('Layer', fontsize=8, color=INK)
    b.set_ylabel('% preferring older option', fontsize=8, color=INK)
    b.set_title('(b) Logit lens: the answer forms late, by content', fontsize=8.5, color=INK, loc='left')
    for ax in axes:
        style(ax)
    Path('neurips/figs').mkdir(parents=True, exist_ok=True)
    fig.savefig(f'neurips/figs/mech_{tag}.pdf')
    fig.savefig(f'neurips/figs/mech_{tag}.png', dpi=200)
    print('saved', tag)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'qwen3_4b')
