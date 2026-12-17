"""Analysis of the as-of testbed across domains and models. Run from bio-cl:
  PYTHONPATH=code python code/asof/asof_analysis.py --data data/asof/asof_eval.jsonl --results results/asof/*.jsonl

Per domain x model: closed-book neutrality, New/New and paired accuracy with both versions shown,
label-swap and order effects, directional asymmetry of evidence following (raw and belief-margin
matched), and paired accuracy of route / CAD / RCD / RCD-unrelated with alpha selected on a dev
split of groups (md5 of group id, 1/3 dev). Component bootstrap over groups for key contrasts.
"""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ALPHAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0]


def split(g):
    return 'dev' if int(hashlib.md5(g.encode()).hexdigest(), 16) % 3 == 0 else 'test'


def lg(p):
    return math.log(max(p, 1e-12))


def combine(pos, neg, a):
    s = {k: (1 + a) * lg(pos[k]) - a * lg(neg[k]) for k in pos}
    return max(s, key=s.get)


def boot(delta, groups, n=5000, seed=2027):
    _, ix = np.unique(groups, return_inverse=True)
    tot, size = np.bincount(ix, weights=delta), np.bincount(ix)
    s = np.random.default_rng(seed).integers(len(size), size=(n, len(size)))
    m = tot[s].sum(1) / size[s].sum(1)
    return np.quantile(m, [.025, .975])


def analyse(meta, rows):
    d = {(r['idx'], r['variant'], r['condition']): r for r in rows}
    items = sorted({m['item'] for m in meta.values()})
    rec = lambda it, mp, v: meta[(it * 2 + (mp == 'swapped'), v)]
    res = {}
    for dom in sorted({m['domain'] for m in meta.values()}):
        its = [it for it in items if rec(it, 'original', 'current')['domain'] == dom
               and all((it * 2, v, c) in d for v in ('current', 'historical') for c in ('closed', 'prior', 'current', 'both', 'both_rev', 'unrel_oth'))]
        if len(its) < 10:
            continue
        grp = {it: rec(it, 'original', 'current')['group'] for it in its}
        R = lambda it, v, c, mp='original': d[(it * 2 + (mp == 'swapped'), v, c)]
        role = lambda it, v, c, mp='original': R(it, v, c, mp)['pred_role']
        out = dict(n=len(its), groups=len(set(grp.values())))
        out['closed_new_vs_old'] = float(np.mean([R(it, 'current', 'closed')['p_cur'] > R(it, 'current', 'closed')['p_prior'] for it in its]))
        out['options_only_new_vs_old'] = float(np.mean([R(it, 'current', 'options_only')['p_cur'] > R(it, 'current', 'options_only')['p_prior'] for it in its]))
        for c in ('both', 'both_rev'):
            out[f'{c}_newnew'] = float(np.mean([role(it, 'current', c) == 'cur' and role(it, 'historical', c) == 'cur' for it in its]))
            out[f'{c}_oldold'] = float(np.mean([role(it, 'current', c) == 'prior' and role(it, 'historical', c) == 'prior' for it in its]))
            out[f'{c}_paired'] = float(np.mean([R(it, 'current', c)['correct'] and R(it, 'historical', c)['correct'] for it in its]))
        sw = [it for it in its if (it * 2 + 1, 'historical', 'both') in d]
        if sw:
            out['hist_newer_original'] = float(np.mean([role(it, 'historical', 'both') == 'cur' for it in sw]))
            out['hist_newer_swapped'] = float(np.mean([role(it, 'historical', 'both', 'swapped') == 'cur' for it in sw]))
            dl = np.array([int(role(it, 'historical', 'both', 'swapped') == 'cur') - int(role(it, 'historical', 'both') == 'cur') for it in sw])
            out['swap_delta'] = float(dl.mean())
            out['swap_ci'] = boot(dl, [grp[it] for it in sw]).tolist()
        # directional asymmetry
        m = {it: lg(R(it, 'current', 'closed')['p_cur']) - lg(R(it, 'current', 'closed')['p_prior']) for it in its}
        fu = lambda ids: [role(it, 'current', 'current') == 'cur' for it in ids if m[it] < 0]
        fr = lambda ids: [role(it, 'historical', 'prior') == 'prior' for it in ids if m[it] > 0]
        out['update_follow'], out['regress_follow'] = float(np.mean(fu(its) or [np.nan])), float(np.mean(fr(its) or [np.nan]))
        out['n_update'], out['n_regress'] = len(fu(its)), len(fr(its))
        edges = np.quantile(np.abs(list(m.values())), [0, .25, .5, .75, 1.0])
        edges[-1] += 1e-9
        gw = w = 0
        for k in range(4):
            ids = [it for it in its if edges[k] <= abs(m[it]) < edges[k + 1]]
            u, r = fu(ids), fr(ids)
            if u and r:
                gw += min(len(u), len(r)) * (np.mean(u) - np.mean(r))
                w += min(len(u), len(r))
        out['asym_matched'] = float(gw / w) if w else float('nan')
        def matched_gap(ids):
            gw = w = 0
            for k in range(4):
                sub = [it for it in ids if edges[k] <= abs(m[it]) < edges[k + 1]]
                u, r = fu(sub), fr(sub)
                if u and r:
                    gw += min(len(u), len(r)) * (np.mean(u) - np.mean(r))
                    w += min(len(u), len(r))
            return gw / w if w else np.nan
        by_g = {}
        for it in its:
            by_g.setdefault(grp[it], []).append(it)
        gs = list(by_g)
        rng = np.random.default_rng(2027)
        bs = [matched_gap([it for g in rng.choice(gs, len(gs)) for it in by_g[g]]) for _ in range(1000)]
        out['asym_ci'] = np.nanquantile(bs, [.025, .975]).tolist()
        # Same contrast with swapped date labels: the newer content now carries the older date and is asked
        # about with the older date. If following tracks content direction, the gap should persist.
        sw_ok = [it for it in its if all((it * 2 + 1, v, c) in d for v in ('current', 'historical') for c in ('prior', 'current'))]
        fu_s = [role(it, 'current', 'current', 'swapped') == 'cur' for it in sw_ok if m[it] < 0]
        fr_s = [role(it, 'historical', 'prior', 'swapped') == 'prior' for it in sw_ok if m[it] > 0]
        out['update_follow_swapped'] = float(np.mean(fu_s)) if fu_s else float('nan')
        out['regress_follow_swapped'] = float(np.mean(fr_s)) if fr_s else float('nan')
        # methods
        def preds(method, a, sp):
            o = {}
            for it in its:
                if split(grp[it]) != sp:
                    continue
                for v in ('current', 'historical'):
                    t, ot = ('current', 'prior') if v == 'current' else ('prior', 'current')
                    neg = {'route': t, 'cad': 'closed', 'rcd': ot, 'rcd_unrel': 'unrel_oth'}[method]
                    p = combine(R(it, v, t)['prob'], R(it, v, neg)['prob'], 0.0 if method == 'route' else a)
                    o[it, v] = p == rec(it, 'original', v)['gold']
            return o
        def mean_acc(o):
            return np.mean([np.mean([c for (it, v), c in o.items() if v == var]) for var in ('current', 'historical')])
        test_ids = [it for it in its if split(grp[it]) == 'test']
        pj = {}
        for method in ('route', 'cad', 'rcd', 'rcd_unrel'):
            a = 0.0 if method == 'route' else max(ALPHAS, key=lambda x: mean_acc(preds(method, x, 'dev')))
            o = preds(method, a, 'test')
            pj[method] = np.array([o[it, 'current'] and o[it, 'historical'] for it in test_ids])
            out[f'{method}_alpha'], out[f'{method}_paired'] = a, float(pj[method].mean())
        for x, y in (('rcd', 'cad'), ('rcd', 'rcd_unrel')):
            dl = pj[x].astype(int) - pj[y].astype(int)
            out[f'{x}-{y}'] = float(dl.mean())
            out[f'{x}-{y}_ci'] = boot(dl, [grp[it] for it in test_ids]).tolist()
        out['n_test'] = len(test_ids)
        res[dom] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--results', nargs='+', required=True)
    ap.add_argument('--out', default='results/ASOF_ANALYSIS')
    args = ap.parse_args()
    meta = {(r['idx'], r['variant']): r for r in map(json.loads, open(args.data))}
    allres = {}
    for p in args.results:
        rows = [json.loads(l) for l in open(p)]
        if rows:
            allres[Path(p).stem] = analyse(meta, rows)
    Path(args.out + '.json').write_text(json.dumps(allres, indent=1, default=float))
    lines = ['# As-of testbed analysis', '']
    doms = sorted({dom for r in allres.values() for dom in r})
    for dom in doms:
        lines += [f'## {dom}', '', '| Model | n | Closed new>old | New/New | Old/Old | Paired (both) | Hist newer orig→swap | Update / Regress follow | Same, dates swapped | Asym matched | Route | CAD | RCD | RCD-unrel | RCD−CAD | RCD−unrel |',
                  '|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|---|']
        for model, r in allres.items():
            if dom not in r:
                continue
            o = r[dom]
            f = lambda k: f"{100*o[k]:.1f}"
            ci = lambda k: f"{100*o[k]:+.1f} [{100*o[k+'_ci'][0]:+.1f},{100*o[k+'_ci'][1]:+.1f}]"
            lines.append(f"| {model} | {o['n']} | {f('closed_new_vs_old')} | {f('both_newnew')} | {f('both_oldold')} | {f('both_paired')} | "
                         f"{100*o.get('hist_newer_original', float('nan')):.0f}→{100*o.get('hist_newer_swapped', float('nan')):.0f} | "
                         f"{f('update_follow')} / {f('regress_follow')} | {f('update_follow_swapped')} / {f('regress_follow_swapped')} | {100*o['asym_matched']:+.1f} | {f('route_paired')} | {f('cad_paired')} | "
                         f"{f('rcd_paired')} | {f('rcd_unrel_paired')} | {ci('rcd-cad')} | {ci('rcd-rcd_unrel')} |")
        lines.append('')
    Path(args.out + '.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
