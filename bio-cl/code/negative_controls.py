"""Is the RCD gain specific to the alternative version? Run from bio-cl.

Compares RCD (negative = other version's evidence) with RCD-unrelated (negative = length- and
year-matched excerpts of an unrelated guideline; build_negative_controls.py), CAD and routing.
alpha is selected per method on the component development split by mean accuracy; results are
reported on the component test split. The positive context is the queried version's evidence.

Usage: python code/negative_controls.py NAME BASE.jsonl NEG.jsonl [NAME BASE NEG ...]
BASE supplies closed/prior/current/both predictions; NEG supplies unrel_oth (it may also supply
the base conditions, in which case pass the same file twice).
"""
import json
import sys
from pathlib import Path

import numpy as np

from interventions import ALPHAS, combine
from paired_versions import cluster_ci, joint, matched
from make_tables import TEMPO, load_meta
from splits import guideline_components, split_of


def load(paths, meta):
    d = {}
    for p in paths:
        for r in map(json.loads, open(p)):
            if r['variant'] == 'historical' and not meta[r['idx'], 'historical']['hist_valid']:
                continue
            d[r['idx'], r['variant'], r['condition']] = r
    return d


def predict(d, meta, groups, method, a, split):
    out = {}
    for (i, v), m in meta.items():
        if split_of(groups[i]) != split or (v == 'historical' and not m['hist_valid']):
            continue
        tgt, oth = ('current', 'prior') if v == 'current' else ('prior', 'current')
        rows = {c: d.get((i, v, c)) for c in (tgt, oth, 'closed', 'unrel_oth')}
        if None in rows.values():
            continue
        neg = {'route': rows[tgt], 'cad': rows['closed'], 'rcd': rows[oth], 'rcd_unrel': rows['unrel_oth']}[method]
        p = combine(rows[tgt]['prob'], neg['prob'], 0.0 if method == 'route' else a)
        out[i, v] = (p == m['gold'], m['role'][p])
    return out


def mean_acc(out):
    return np.mean([np.mean([c for (i, v), (c, _) in out.items() if v == var]) for var in ('current', 'historical')])


def main(argv):
    meta = load_meta(TEMPO)
    groups = guideline_components(list(meta.values()))
    pairs = matched(meta, groups)
    pgroups = [groups[i] for i in pairs]
    report = ['# Negative-context control for RCD', '',
              'Component split; alpha chosen on development by mean accuracy, reported on test. '
              'RCD-unrelated replaces the alternative version with length-matched excerpts from an unrelated '
              'guideline (different connected component) labelled with the same publication year. '
              f'Paired accuracy over {len(pairs)} test pairs; CIs from 20,000 component bootstrap resamples, unadjusted.', '',
              '| Model | Method | alpha | Current | Historical | Mean | Paired |', '|---|---|---:|---:|---:|---:|---:|']
    contrasts, summary = [], {}
    for k in range(0, len(argv), 3):
        name, base, neg = argv[k:k + 3]
        d = load([base, neg], meta)
        res = {}
        tests = {}
        for method in ('route', 'cad', 'rcd', 'rcd_unrel'):
            a = 0.0 if method == 'route' else max(ALPHAS, key=lambda x: mean_acc(predict(d, meta, groups, method, x, 'dev')))
            tests[method] = (a, predict(d, meta, groups, method, a, 'test'))
        keep = [i for i in pairs if all((i, v) in t for _, t in tests.values() for v in ('current', 'historical'))]
        kgroups = [groups[i] for i in keep]
        for method, (a, test) in tests.items():
            test = {k: x for k, x in test.items() if k[0] in set(keep)}
            cur = np.mean([c for (i, v), (c, _) in test.items() if v == 'current'])
            his = np.mean([c for (i, v), (c, _) in test.items() if v == 'historical'])
            pj = joint(test, keep)
            res[method] = (a, test, pj)
            report.append(f'| {name} (n={len(keep)}) | {method} | {a:g} | {100*cur:.1f} | {100*his:.1f} | {100*(cur+his)/2:.1f} | {100*pj.mean():.1f} |')
            summary.setdefault(name, {})[method] = dict(alpha=a, current=cur, historical=his, paired=float(pj.mean()))
        for x, y in (('rcd', 'rcd_unrel'), ('rcd_unrel', 'cad'), ('rcd_unrel', 'route')):
            delta = res[x][2].astype(int) - res[y][2].astype(int)
            lo, hi = 100 * cluster_ci(delta, kgroups)
            contrasts.append(f'| {name} | {x} − {y} | {100*delta.mean():+.1f} | [{lo:+.1f}, {hi:+.1f}] |')
            summary[name][f'{x}-{y}'] = dict(delta=float(delta.mean()), ci=[lo / 100, hi / 100])
    report += ['', '| Model | Paired-accuracy contrast | Δ (pp) | 95% CI |', '|---|---|---:|---|'] + contrasts
    Path('results/NEGATIVE_CONTROLS.md').write_text('\n'.join(report) + '\n')
    Path('results/negative_controls.json').write_text(json.dumps(summary, indent=1, default=float))
    print('\n'.join(report))


if __name__ == '__main__':
    main(sys.argv[1:])
