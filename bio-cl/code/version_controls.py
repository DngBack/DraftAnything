"""Analyse the crossed year-label x passage-order diagnostic. Run from bio-cl.

Usage: python code/version_controls.py results/vc_<model>.jsonl [...]

Roles refer to the original recommendation content (cur = content of the newer guideline).
Under swapped labels the question asks about the other year and the passages carry each other's
year, so the correct content is unchanged. Comparisons are paired by source query and resampled by
connected guideline component.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CELLS = [(m, o) for m in ('original', 'swapped') for o in ('prior-first', 'current-first')]


def cluster_ci(delta, groups, seed=2027, draws=20000):
    _, ix = np.unique(groups, return_inverse=True)
    totals, sizes = np.bincount(ix, weights=delta), np.bincount(ix)
    rng = np.random.default_rng(seed)
    s = rng.integers(len(sizes), size=(draws, len(sizes)))
    means = totals[s].sum(axis=1) / sizes[s].sum(axis=1)
    return np.quantile(means, [.025, .975])


def main(paths):
    meta = {(r['idx'], r['variant']): r for r in map(json.loads, open('data/processed/version_controls.jsonl'))}
    report = ['# Year-label x passage-order diagnostic', '',
              'Answerable component-test items (both versions judge-supported). Each source query appears in four cells. '
              '"Newer content" is the recommendation of the guideline published later in reality. '
              'Under swapped labels each version carries the other year and the question asks for the other year, '
              'so the correct content is unchanged. Dates inside passage text are not edited. '
              'CIs: 20,000 component bootstrap resamples, paired by source query, unadjusted.', '']
    summary = {}
    for path in paths:
        rows = [json.loads(l) for l in open(path)]
        model = rows[0]['model']
        cell = defaultdict(dict)
        for r in rows:
            m = meta[r['idx'], r['variant']]
            cell[m['variant'], m['year_mapping'], m['passage_order']][m['source_idx']] = (r['correct'], r['pred_role'])
        comp = {m['source_idx']: m['component'] for m in meta.values()}
        report += [f'## {Path(path).stem} ({model})', '',
                   '| Query | Labels | Order | n | Accuracy | Newer content | Older content |',
                   '|---|---|---|---:|---:|---:|---:|']
        summary[model] = {}
        for v in ('current', 'historical'):
            for mp, o in CELLS:
                d = cell[v, mp, o]
                acc = np.mean([c for c, _ in d.values()])
                new = np.mean([r == 'cur' for _, r in d.values()])
                old = np.mean([r == 'prior' for _, r in d.values()])
                summary[model][f'{v}|{mp}|{o}'] = dict(n=len(d), acc=acc, newer=new, older=old)
                report.append(f'| {v} | {mp} | {o} | {len(d)} | {100*acc:.1f} | {100*new:.1f} | {100*old:.1f} |')
        report += ['', '| Contrast (choice of newer content) | Query | Δ (pp) | 95% CI |', '|---|---|---:|---|']
        for v in ('current', 'historical'):
            for name in ('labels', 'order'):
                deltas, groups = [], []
                for o in ('prior-first', 'current-first') if name == 'labels' else ('original', 'swapped'):
                    a = cell[v, 'swapped', o] if name == 'labels' else cell[v, o, 'current-first']
                    b = cell[v, 'original', o] if name == 'labels' else cell[v, o, 'prior-first']
                    for s in sorted(a.keys() & b.keys()):
                        deltas.append(int(a[s][1] == 'cur') - int(b[s][1] == 'cur'))
                        groups.append(comp[s])
                deltas = np.array(deltas)
                lo, hi = 100 * cluster_ci(deltas, groups)
                label = 'swapped − original labels' if name == 'labels' else 'current-first − prior-first order'
                summary[model][f'delta_newer|{v}|{name}'] = dict(delta=float(deltas.mean()), ci=[lo / 100, hi / 100])
                report.append(f'| {label} | {v} | {100*deltas.mean():+.1f} | [{lo:+.1f}, {hi:+.1f}] |')
        report.append('')
    Path('results/VERSION_CONTROLS.md').write_text('\n'.join(report) + '\n')
    Path('results/version_controls.json').write_text(json.dumps(summary, indent=1, default=float))
    print('\n'.join(report))


if __name__ == '__main__':
    main(sys.argv[1:])
