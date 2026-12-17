"""AdaCAD baseline (Wang et al., NAACL 2025) from stored option distributions. Run from bio-cl.

alpha = JSD(p(.|q, E_t) || p(.|q)) per query (natural log), then the CAD combination
(1+alpha) log p(.|q,E_t) - alpha log p(.|q). No hyperparameters are tuned. We also report the
same adaptive rule with the alternative version as negative ("adaptive RCD").
Component test split; paired accuracy over matched pairs; component bootstrap CIs (unadjusted).
"""
import json
import math
from pathlib import Path

import numpy as np

from make_tables import MODELS, TEMPO, load_meta, load_results
from paired_versions import cluster_ci, joint, matched
from splits import guideline_components


def jsd(p, q):
    m = {k: .5 * (p[k] + q[k]) for k in p}
    kl = lambda a: sum(a[k] * math.log(max(a[k], 1e-12) / max(m[k], 1e-12)) for k in a if a[k] > 0)
    return .5 * kl(p) + .5 * kl(q)


def adaptive(pos, neg):
    a = jsd(pos, neg)
    s = {k: (1 + a) * math.log(max(pos[k], 1e-12)) - a * math.log(max(neg[k], 1e-12)) for k in pos}
    return max(s, key=s.get)


def main():
    meta = load_meta(TEMPO)
    groups = guideline_components(list(meta.values()))
    pairs = matched(meta, groups)
    pg = [groups[i] for i in pairs]
    audit = json.loads(Path('results/evaluation_audit_component.json').read_text())
    choice = {r['model']: r for r in audit['comparisons'] if r['dataset'] == 'TempoMed' and r['baseline'] == 'cad'}
    lines = ['# AdaCAD baseline', '', f'{len(pairs)} component-test pairs. Paired accuracy (%). RCD uses dev-selected settings.', '',
             '| Model | Route | AdaCAD | Adaptive RCD | RCD | RCD − AdaCAD (pp) | 95% CI |', '|---|---:|---:|---:|---:|---:|---|']
    from make_tables import predict
    out = {}
    for path, name in MODELS:
        d = load_results(path, meta)
        res = {m: {} for m in ('route', 'adacad', 'adarcd')}
        for i in pairs:
            for v in ('current', 'historical'):
                m = meta[i, v]
                tgt, oth = ('current', 'prior') if v == 'current' else ('prior', 'current')
                rt, ro, rc = (d[i, v, c] for c in (tgt, oth, 'closed'))
                for meth, p in (('route', rt['pred']), ('adacad', adaptive(rt['prob'], rc['prob'])),
                                ('adarcd', adaptive(rt['prob'], ro['prob']))):
                    res[meth][i, v] = (p == m['gold'], m['role'][p])
        c = choice[name]
        rcd = predict(d, meta, c['positive'], c['alpha'], None, set(pairs).__contains__)
        js = {k: joint(r, pairs) for k, r in res.items()}
        jr = joint(rcd, pairs)
        delta = jr.astype(int) - js['adacad'].astype(int)
        lo, hi = 100 * cluster_ci(delta, pg)
        lines.append(f"| {name} | {100*js['route'].mean():.1f} | {100*js['adacad'].mean():.1f} | {100*js['adarcd'].mean():.1f} | "
                     f"{100*jr.mean():.1f} | {100*delta.mean():.1f} | [{lo:.1f}, {hi:.1f}] |")
        out[name] = dict(route=js['route'].mean(), adacad=js['adacad'].mean(), adarcd=js['adarcd'].mean(), rcd=jr.mean(),
                         delta=delta.mean(), ci=[lo / 100, hi / 100])
    Path('results/ADACAD.md').write_text('\n'.join(lines) + '\n')
    Path('results/adacad.json').write_text(json.dumps(out, indent=1, default=float))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
