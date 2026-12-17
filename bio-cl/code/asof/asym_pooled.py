"""Pooled directional asymmetry across models with a shared group bootstrap. Run from bio-cl:
  PYTHONPATH=code python code/asof/asym_pooled.py data/asof/asof_eval_v1.jsonl results/asof_v1/*.jsonl
Each bootstrap sample resamples document groups once and recomputes the belief-matched gap for every
model on the same sample; the statistic is the mean gap across models.
"""
import json
import math
import sys

import numpy as np


def lg(p):
    return math.log(max(p, 1e-12))


def main(data, paths):
    meta = {(r['idx'], r['variant']): r for r in map(json.loads, open(data))}
    models = {}
    for p in paths:
        d = {(r['idx'], r['variant'], r['condition']): r for r in map(json.loads, open(p))}
        if d:
            models[p.split('/')[-1][:-6]] = d
    out = {}
    for dom in sorted({m['domain'] for m in meta.values()}):
        items = sorted({m['item'] for m in meta.values() if m['domain'] == dom})
        grp = {it: meta[(it * 2, 'current')]['group'] for it in items}
        per = {}
        for name, d in models.items():
            its = [it for it in items if all((it * 2, v, c) in d for v in ('current', 'historical') for c in ('closed', 'prior', 'current'))]
            if not its:
                continue
            mg = {it: lg(d[it * 2, 'current', 'closed']['p_cur']) - lg(d[it * 2, 'current', 'closed']['p_prior']) for it in its}
            edges = np.quantile(np.abs(list(mg.values())), [0, .25, .5, .75, 1.0])
            edges[-1] += 1e-9
            up = {it: d[it * 2, 'current', 'current']['pred_role'] == 'cur' for it in its if mg[it] < 0}
            rg = {it: d[it * 2, 'historical', 'prior']['pred_role'] == 'prior' for it in its if mg[it] > 0}
            q = {it: next(k for k in range(4) if edges[k] <= abs(mg[it]) < edges[k + 1]) for it in its}
            per[name] = (up, rg, q)

        def gap(sample):
            gs = []
            for up, rg, q in per.values():
                gw = w = 0
                for k in range(4):
                    u = [up[it] for it in sample if it in up and q[it] == k]
                    r = [rg[it] for it in sample if it in rg and q[it] == k]
                    if u and r:
                        gw += min(len(u), len(r)) * (np.mean(u) - np.mean(r))
                        w += min(len(u), len(r))
                if w:
                    gs.append(gw / w)
            return np.mean(gs)
        by = {}
        for it in items:
            by.setdefault(grp[it], []).append(it)
        G = list(by)
        rng = np.random.default_rng(2027)
        est = gap(items)
        bs = [gap([it for g in rng.choice(G, len(G)) for it in by[g]]) for _ in range(1000)]
        lo, hi = np.quantile(bs, [.025, .975])
        out[dom] = dict(models=len(per), pooled=float(est), ci=[float(lo), float(hi)], p_le0=float(np.mean(np.array(bs) <= 0)))
        print(f"{dom}: {len(per)} models, pooled matched gap {100*est:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}], bootstrap P(<=0)={np.mean(np.array(bs)<=0):.3f}")
    tag = data.split('/')[-1].replace('asof_eval_', '').replace('.jsonl', '')
    json.dump(out, open(f'results/asym_pooled_{tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
