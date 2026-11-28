"""Figures for the A*-target draft (paper/astar). Run from hand_writting/PartScribe:

    python paper/astar/make_figs_astar.py

Reads only result files (no GPU): gate evaluations (3 sampling seeds), the per-char report, the placement
report and its font correlation, and the RQ5 downstream runs. Writes paper/astar/figures/*.pdf and a
numbers.json with every value quoted in the text, so the paper can be checked against the runs.
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path('paper/astar/figures')
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Sans'})
ARMS = [('char', 'atomic', '#9e9e9e'), ('glyph', 'glyph image', '#d9822b'),
        ('nfdsum', 'NFD summed', '#8fb8de'), ('nfd', 'NFD tokens', '#1f6fb2')]
NUM = {}


def gate_seeds(weights='raw'):
    R = Path('runs/eval/gate_visual_100k')
    out = {}
    for arm, *_ in ARMS:
        v = []
        for s in (0, 1, 2):
            d = R / weights if s == 0 else R / f'seed{s}' / weights
            g = json.loads((d / f'{arm}.json').read_text())['generated']
            v.append({k: g[k].get('pair_acc') for k in ('C1+C2', 'C1_tone_on_new_base',
                                                       'C2_stacked_pair_seen_on_other_base', 'C3_stacked_pair_never_seen')}
                     | {'control': g['control']['acc']})
        out[arm] = v
    return out


def fig_representations():
    g = gate_seeds('raw')
    groups = [('C1+C2', 'C1 ∪ C2'), ('C1_tone_on_new_base', 'C1'), ('C2_stacked_pair_seen_on_other_base', 'C2'),
              ('C3_stacked_pair_never_seen', 'C3'), ('control', 'control')]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    x = np.arange(len(groups))
    for k, (arm, name, col) in enumerate(ARMS):
        m = [np.mean([s[gk] for s in g[arm]]) for gk, _ in groups]
        sd = [np.std([s[gk] for s in g[arm]]) for gk, _ in groups]
        ax.bar(x + (k - 1.5) * 0.2, m, 0.2, yerr=sd, color=col, label=name, capsize=1.5, error_kw={'lw': 0.6})
        NUM[f'gate_raw_{arm}'] = {gk: [round(float(np.mean([s[gk] for s in g[arm]])), 3),
                                       round(float(np.std([s[gk] for s in g[arm]])), 3)] for gk, _ in groups}
    ax.set_xticks(x, [n for _, n in groups])
    ax.set_ylabel('pair_ok')
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=2, fontsize=6.5, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(OUT / 'representations.pdf'); fig.savefig(OUT / 'representations.png', dpi=200)


def fig_placement():
    rep = json.loads(Path('docs/audit/placement_a2d_100k_ema.json').read_text())['by_role']
    order = ['acute', 'grave', 'hook', 'tilde', 'breve', 'circumflex', 'horn', 'letter', 'dot_below']
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 1.9), gridspec_kw={'width_ratios': [1.25, 1]})
    for k, role in enumerate(order):
        for case, col, dx in (('lower', '#1f6fb2', -0.15), ('upper', '#d9822b', 0.15)):
            r = rep[f'{role}|{case}']
            a.errorbar(k + dx, r['mu_y'], yerr=r['mu_y_sd'], fmt='o', ms=2.5, color=col, lw=0.7,
                       label=case if k == 0 else None)
    a.set_xticks(range(len(order)), [o.replace('_', ' ') for o in order], rotation=60, fontsize=6.5)
    a.set_ylim(8, 0)
    a.set_ylabel('learned μ_y (latent row)')
    a.legend(fontsize=6.5, frameon=False)
    c = json.loads(Path('docs/audit/placement_vs_font_a2d_100k.json').read_text())
    xs = [i['font_mark_cy'] for i in c['items']]
    ys = [i['learned_mu_y'] for i in c['items']]
    up = [i['char'].isupper() for i in c['items']]
    b.scatter([x for x, u in zip(xs, up) if not u], [y for y, u in zip(ys, up) if not u], s=7, color='#1f6fb2')
    b.scatter([x for x, u in zip(xs, up) if u], [y for y, u in zip(ys, up) if u], s=7, color='#d9822b')
    b.set_xlabel('font mark centre (rel.)')
    b.set_ylabel('learned μ_y (rel.)')
    b.text(0.05, 0.92, f"r = {c['pearson']:.2f}", transform=b.transAxes, fontsize=7)
    b.set_xlim(0, 1); b.set_ylim(0, 1)
    NUM['placement_font_corr'] = {'pearson': round(c['pearson'], 3), 'spearman': round(c['spearman'], 3), 'n': c['n']}
    fig.tight_layout()
    fig.savefig(OUT / 'placement.pdf'); fig.savefig(OUT / 'placement.png', dpi=200)


def fig_downstream():
    arms = [('none', 'real only'), ('font', '+ fonts'), ('char', '+ atomic'), ('glyph', '+ glyph'),
            ('vatr', '+ VATr++'), ('nfd', '+ NFD (ours)'), ('nfda2d', '+ NFD+2D'), ('oracle', 'oracle')]
    m, sd, names = [], [], []
    for a, n in arms:
        rs = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(f'runs/rq5/{a}_s?/final.json'))]
        v = [r['heldout_char_acc'] for r in rs]
        m.append(np.mean(v)); sd.append(np.std(v)); names.append(n)
        NUM[f'rq5_{a}'] = {'heldout_char_acc': [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)],
                           'control_cer': round(float(np.mean([r['control_cer'] for r in rs])), 4), 'n_seeds': len(v)}
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    cols = ['#bdbdbd', '#bdbdbd', '#9e9e9e', '#d9822b', '#a0522d', '#1f6fb2', '#4f8fc9', '#555555']
    ax.bar(range(len(m)), m, yerr=sd, color=cols, capsize=1.5, error_kw={'lw': 0.6})
    ax.set_xticks(range(len(m)), names, rotation=25, fontsize=6.5, ha='right')
    ax.set_ylabel('held-out char acc.')
    ax.set_ylim(0, 0.85)
    fig.tight_layout()
    fig.savefig(OUT / 'downstream.pdf'); fig.savefig(OUT / 'downstream.png', dpi=200)


def numbers_v2():
    R = Path('runs/eval/protocol_v2_100k')
    for w in ('raw', 'ema'):
        diffs = []
        for s in (0, 1, 2):
            d = json.loads((R / f'seed{s}' / w / 'compare_glyph_vs_nfd_pair_ok.json').read_text())
            diffs.append({k: [round(d[k]['A'], 3), round(d[k]['B'], 3), round(d[k]['diff_B_minus_A'], 3),
                              [round(x, 3) for x in d[k]['ci95']]] for k in ('C1+C2', 'C3_stacked_pair_never_seen')})
        NUM[f'protocol_v2_{w}_glyph_vs_nfd'] = diffs


if __name__ == '__main__':
    numbers_v2()
    fig_representations()
    fig_placement()
    fig_downstream()
    Path('paper/astar/figures/numbers.json').write_text(json.dumps(NUM, ensure_ascii=False, indent=1))
    print(json.dumps(NUM, ensure_ascii=False)[:1500])
