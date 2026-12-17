"""One table of TempoMed diagnostics for every model (bf16 paper configuration). Run from bio-cl:
  PYTHONPATH=code python code/diag_summary.py
Inputs: results/diag/{vc,neg,progress,progress_pass}_<tag>.jsonl and results/<tag>_v2.jsonl.
Writes results/DIAG_SUMMARY.md and results/diag_summary.json.
"""
import json
from pathlib import Path

import numpy as np

import negative_controls as nc
from make_tables import TEMPO, load_meta
from paired_versions import cluster_ci, joint, matched
from splits import guideline_components

TAGS = [('qwen3_4b', 'Qwen3-4B', 'results/qwen3_4b_v2.jsonl'), ('qwen3_8b', 'Qwen3-8B', 'results/qwen3_8b_v2.jsonl'),
        ('qwen3_14b', 'Qwen3-14B', 'results/qwen3_14b_v2.jsonl'), ('qwen3_32b', 'Qwen3-32B', 'results/qwen3_32b_v2.jsonl'),
        ('olmo2_7b', 'OLMo-2-7B', None), ('olmo2_13b', 'OLMo-2-13B', 'results/olmo2_13b_v2.jsonl'),
        ('mistral24b', 'Mistral-24B', 'results/mistral24b_v2.jsonl'), ('phi4', 'Phi-4', 'results/phi4_v2.jsonl')]


def vc_effects(path):
    meta = {(r['idx'], r['variant']): r for r in map(json.loads, open('data/processed/version_controls.jsonl'))}
    cell = {}
    for r in map(json.loads, open(path)):
        m = meta[r['idx'], r['variant']]
        cell.setdefault((m['variant'], m['year_mapping'], m['passage_order']), {})[m['source_idx']] = (r['pred_role'] == 'cur', m['component'])
    out = {}
    for name, a, b in (('swap', ('swapped',), ('original',)), ('order', ('current-first',), ('prior-first',))):
        d, g = [], []
        for o in (('prior-first', 'current-first') if name == 'swap' else ('original', 'swapped')):
            A = cell['historical', 'swapped', o] if name == 'swap' else cell['historical', o, 'current-first']
            B = cell['historical', 'original', o] if name == 'swap' else cell['historical', o, 'prior-first']
            for s in A.keys() & B.keys():
                d.append(int(A[s][0]) - int(B[s][0]))
                g.append(A[s][1])
        lo, hi = cluster_ci(np.array(d, float), g)
        out[name] = (float(np.mean(d)), float(lo), float(hi))
    out['hist_newer'] = float(np.mean([v[0] for k, c in cell.items() if k[0] == 'historical' for v in c.values()]))
    return out


def probe(path):
    by = {}
    for r in map(json.loads, open(path)):
        by.setdefault(r['idx'], {})[r['order']] = r
    it = [((v['new-first']['p_new'] + v['old-first']['p_new']) / 2, v['new-first']['year_current']) for v in by.values() if len(v) == 2]
    return float(np.mean([p > .5 for p, _ in it])), float(np.mean([p > .5 for p, y in it if y >= 2025]))


def main():
    meta = load_meta(TEMPO)
    groups = guideline_components(list(meta.values()))
    pairs = matched(meta, groups)
    rows, summ = [], {}
    for tag, name, base in TAGS:
        r = {}
        f = Path(f'results/diag/vc_{tag}.jsonl')
        if f.exists():
            r['vc'] = vc_effects(f)
        for kind in ('progress', 'progress_pass'):
            f = Path(f'results/diag/{kind}_{tag}.jsonl')
            if f.exists():
                r[kind] = probe(f)
        neg = Path(f'results/diag/neg_{tag}.jsonl')
        if neg.exists() and base:
            d = nc.load([base, str(neg)], meta)
            res = {}
            for method in ('cad', 'rcd', 'rcd_unrel'):
                a = max(nc.ALPHAS, key=lambda x: nc.mean_acc(nc.predict(d, meta, groups, method, x, 'dev')))
                res[method] = nc.predict(d, meta, groups, method, a, 'test')
            keep = [i for i in pairs if all((i, v) in res['rcd_unrel'] for v in ('current', 'historical'))]
            pj = {m: joint(o, keep) for m, o in res.items()}
            dl = pj['rcd'].astype(int) - pj['rcd_unrel'].astype(int)
            lo, hi = cluster_ci(dl, [groups[i] for i in keep])
            r['neg'] = dict(cad=float(pj['cad'].mean()), rcd=float(pj['rcd'].mean()), unrel=float(pj['rcd_unrel'].mean()),
                            delta=(float(dl.mean()), float(lo), float(hi)))
        summ[name] = r
        fmt = lambda t: f'{100*t[0]:+.1f} [{100*t[1]:+.1f}, {100*t[2]:+.1f}]'
        rows.append(f"| {name} | {100*r['vc']['hist_newer']:.1f} | {fmt(r['vc']['swap'])} | {fmt(r['vc']['order'])} | "
                    if 'vc' in r else f'| {name} | – | – | – | ')
        rows[-1] += (f"{100*r['progress'][0]:.1f} / {100*r['progress'][1]:.1f} | " if 'progress' in r else '– | ')
        rows[-1] += (f"{100*r['progress_pass'][0]:.1f} / {100*r['progress_pass'][1]:.1f} | " if 'progress_pass' in r else '– | ')
        rows[-1] += (f"{100*r['neg']['cad']:.1f} / {100*r['neg']['unrel']:.1f} / {100*r['neg']['rcd']:.1f} | {fmt(r['neg']['delta'])} |"
                     if 'neg' in r else '– | – |')
    lines = ['# TempoMed diagnostics, all models (bf16 paper configuration)', '',
             'Hist newer: share of historical answers choosing the newer content across the four label/order cells (200 judge-supported pairs). '
             'Swap/order: change in that share (component bootstrap 95% CI). Dating probe: order-debiased accuracy, all / 2025+ revisions. '
             'Negative control: paired accuracy of CAD / RCD with unrelated negative / RCD, and RCD minus unrelated.', '',
             '| Model | Hist newer | Label swap Δ | Newer-first Δ | Probe options | Probe passages | CAD / unrel / RCD | RCD − unrel |',
             '|---|---:|---|---|---|---|---|---|'] + rows
    Path('results/DIAG_SUMMARY.md').write_text('\n'.join(lines) + '\n')
    Path('results/diag_summary.json').write_text(json.dumps(summ, indent=1))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()


def latex():
    s = json.loads(Path('results/diag_summary.json').read_text())
    L = [r'\begin{table}[t]\centering\small', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{lrrrrrr}', r'\toprule',
         r' & Historical & \multicolumn{2}{c}{Change (pp)} & \multicolumn{2}{c}{Dating probe (\%)} & RCD $-$ \\',
         r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
         r'Model & newer (\%) & dates swapped & newer first & excerpts & 2025+ & unrelated (pp) \\', r'\midrule']
    for name, r in s.items():
        c = lambda t: f'{100*t[0]:+.1f}'
        neg = f"{100*r['neg']['delta'][0]:+.1f}" if 'neg' in r else '--'
        L.append(f"{name} & {100*r['vc']['hist_newer']:.1f} & {c(r['vc']['swap'])} & {c(r['vc']['order'])} & "
                 f"{100*r['progress_pass'][0]:.1f} & {100*r['progress_pass'][1]:.1f} & {neg}" + r' \\')
    L += [r'\bottomrule\end{tabular}\end{adjustbox}',
          r'\caption{TempoMed diagnostics. Historical newer: share of historical answers that choose the newer content on 200 '
          r'evidence-supported pairs, pooled over date mappings and orders. Changes when the dates of the two versions are swapped '
          r'and when the newer passages come first. Dating probe: order-debiased accuracy at identifying the more recent of two '
          r'authentic excerpts with years masked, overall and for revisions from 2025 or later. Last column: paired accuracy of '
          r'\textsc{RCD} minus the same contrast with unrelated text (all 95\% component bootstrap intervals exclude zero).}',
          r'\label{tab:diag}\end{table}']
    Path('neurips/generated').mkdir(parents=True, exist_ok=True)
    Path('neurips/generated/diag.tex').write_text('\n'.join(L) + '\n')


if __name__ == '__main__' and len(__import__('sys').argv) > 1 and __import__('sys').argv[1] == 'latex':
    latex()
