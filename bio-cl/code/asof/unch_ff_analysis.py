"""Unchanged-content control and free-form results. Run from bio-cl: python code/asof/unch_ff_analysis.py"""
import glob
import json
from pathlib import Path

import numpy as np

out = ['# Unchanged-content control and free-form answers', '']
meta = {(r['idx'], r['variant']): r for r in map(json.loads, open('data/asof/asof_eval_unchanged.jsonl'))} if Path('data/asof/asof_eval_unchanged.jsonl').exists() else {}
if meta:
    out += ['## Unchanged content (both queries share the gold answer)', '',
            '| Model | n | Both versions: current / historical / paired | Picks the "other release" distractor | Closed-book current |', '|---|---:|---|---:|---:|']
    for f in sorted(glob.glob('results/asof_unch/*.jsonl')):
        d = {(r['idx'], r['variant'], r['condition']): r for r in map(json.loads, open(f))}
        items = sorted({i for (i, v) in meta if v == 'current' and (i, 'current', 'both') in d})
        cur = np.mean([d[i, 'current', 'both']['correct'] for i in items])
        his = np.mean([d[i, 'historical', 'both']['correct'] for i in items])
        pair = np.mean([d[i, 'current', 'both']['correct'] and d[i, 'historical', 'both']['correct'] for i in items])
        alt = np.mean([d[i, v, 'both']['pred_role'] == 'distractor_alt' for i in items for v in ('current', 'historical')])
        cb = np.mean([d[i, 'current', 'closed']['correct'] for i in items])
        out.append(f'| {Path(f).stem} | {len(items)} | {100*cur:.1f} / {100*his:.1f} / {100*pair:.1f} | {100*alt:.1f} | {100*cb:.1f} |')
    out.append('')
out += ['## Free-form (both versions shown; judge: reference agreement)', '', '| Model | Domain | n pairs | Paired | New/New | Old/Old | Neither (any query) |', '|---|---|---:|---:|---:|---:|---:|']
for f in sorted(glob.glob('results/asof_ff/*_judged.jsonl')):
    rows = [json.loads(l) for l in open(f)]
    by = {}
    for r in rows:
        by.setdefault((r['domain'], r['item']), {})[r['variant']] = r['label']
    for dom in sorted({k[0] for k in by}):
        ps = [v for k, v in by.items() if k[0] == dom and len(v) == 2]
        out.append(f"| {Path(f).stem.replace('_judged', '')} | {dom} | {len(ps)} | {100*np.mean([p['current'] == 'NEW' and p['historical'] == 'OLD' for p in ps]):.1f} | "
                   f"{100*np.mean([p['current'] == 'NEW' and p['historical'] == 'NEW' for p in ps]):.1f} | {100*np.mean([p['current'] == 'OLD' and p['historical'] == 'OLD' for p in ps]):.1f} | "
                   f"{100*np.mean([x == 'NEITHER' for p in ps for x in p.values()]):.1f} |")
Path('results/UNCH_FF.md').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
