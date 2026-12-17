"""Cue competition between date labels and content recency. Run from bio-cl:
  python code/asof/cue_competition.py results/asof_v1/probe_qwen3_4b.jsonl results/asof_v1/*.jsonl

With both versions shown, the four records of an item cross
  asked date: earlier (cur-swapped, hist-original) vs later (cur-original, hist-swapped), and
  label target: the passage carrying the asked date holds the newer content (cur-orig, cur-swap)
                or the older content (hist-orig, hist-swap).
Outcome: the newer content is chosen. Label effect = P(new | label->new) - P(new | label->old);
recency-cue effect = P(new | asked later) - P(new | asked earlier). Items are split by how much the
newer answer looks newer than the older one to a dating probe (|p_new - 0.5|, tertiles), pooled
over models with a group bootstrap.
"""
import json
import sys

import numpy as np


def main(probe_path, paths):
    meta = {(r['idx'], r['variant']): r for r in map(json.loads, open('data/asof/asof_eval_v1.jsonl'))}
    pr = {}
    for r in map(json.loads, open(probe_path)):
        pr.setdefault(r['idx'] // 2, []).append(r['p_new'])
    cue = {it: abs(np.mean(v) - .5) for it, v in pr.items() if len(v) == 2}
    models = {}
    for p in paths:
        if 'probe' in p:
            continue
        d = {}
        for r in map(json.loads, open(p)):
            if r['condition'] == 'both':
                d[r['idx'], r['variant']] = r['pred_role'] == 'cur'
        if d:
            models[p.split('/')[-1][:-6]] = d
    out = {}
    for dom in ('medicine', 'software'):
        items = [it for it in cue if meta[(it * 2, 'current')]['domain'] == dom]
        q = np.quantile([cue[it] for it in items], [1 / 3, 2 / 3])
        tert = {it: 0 if cue[it] <= q[0] else 1 if cue[it] <= q[1] else 2 for it in items}
        grp = {it: meta[(it * 2, 'current')]['group'] for it in items}

        def effects(sample, t):
            lab, rec = [], []
            for d in models.values():
                ids = [it for it in sample if tert[it] == t and all(k in d for k in
                       ((it * 2, 'current'), (it * 2 + 1, 'current'), (it * 2, 'historical'), (it * 2 + 1, 'historical')))]
                if not ids:
                    continue
                co = np.mean([d[it * 2, 'current'] for it in ids])        # later, label->new
                cs = np.mean([d[it * 2 + 1, 'current'] for it in ids])    # earlier, label->new
                ho = np.mean([d[it * 2, 'historical'] for it in ids])     # earlier, label->old
                hs = np.mean([d[it * 2 + 1, 'historical'] for it in ids]) # later, label->old
                lab.append((co + cs) / 2 - (ho + hs) / 2)
                rec.append((co + hs) / 2 - (cs + ho) / 2)
            return np.mean(lab), np.mean(rec)

        by = {}
        for it in items:
            by.setdefault(grp[it], []).append(it)
        G = list(by)
        rng = np.random.default_rng(2027)
        res = {}
        for t in range(3):
            est = effects(items, t)
            bs = np.array([effects([it for g in rng.choice(G, len(G)) for it in by[g]], t) for _ in range(500)])
            res[t] = dict(n=sum(tert[it] == t for it in items), label=float(est[0]), label_ci=np.quantile(bs[:, 0], [.025, .975]).tolist(),
                          recency=float(est[1]), recency_ci=np.quantile(bs[:, 1], [.025, .975]).tolist())
            print(f"{dom} cue tertile {t} (n={res[t]['n']}): label effect {100*est[0]:+.1f} [{100*res[t]['label_ci'][0]:+.1f},{100*res[t]['label_ci'][1]:+.1f}]  "
                  f"recency-cue effect {100*est[1]:+.1f} [{100*res[t]['recency_ci'][0]:+.1f},{100*res[t]['recency_ci'][1]:+.1f}]")
        out[dom] = res
    json.dump(dict(models=list(models), results=out), open('results/cue_competition.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
