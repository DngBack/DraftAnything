"""Unrelated-guideline negative context for RCD. Run from bio-cl.

For every query, the RCD negative is the evidence of the other version of the same guideline.
This control replaces it with excerpts of the same kind (prior or current) from a guideline in a
different connected component, chosen to match the character length of the replaced evidence and
relabelled with the replaced evidence's publication year. Positive context, options and gold are
unchanged. Score with eval_mcq.py --conditions unrel_oth.
"""
import argparse
import hashlib
import json
from pathlib import Path

from splits import guideline_components


def length(passages):
    return sum(len(p['text']) for p in passages)


def tiebreak(*keys):
    return int(hashlib.md5('|'.join(map(str, keys)).encode()).hexdigest(), 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/processed/tempomed_conditions.jsonl')
    ap.add_argument('--out', default='data/processed/negative_controls.jsonl')
    args = ap.parse_args()
    records = list(map(json.loads, open(args.data)))
    groups = guideline_components(records)
    items = {r['idx']: r for r in records if r['variant'] == 'current'}
    donors = {kind: [(i, length(r['evidence'][kind])) for i, r in items.items() if r['evidence'][kind]]
              for kind in ('prior', 'current')}
    choice, gaps = {}, []
    for i, r in items.items():
        for kind in ('prior', 'current'):
            if not r['evidence'][kind]:
                continue
            target = length(r['evidence'][kind])
            j, n = min(((j, n) for j, n in donors[kind] if groups[j] != groups[i]),
                       key=lambda x: (abs(x[1] - target), tiebreak(i, kind, x[0])))
            year = r['evidence'][kind][0]['year']
            choice[i, kind] = (j, [dict(text=p['text'], year=year) for p in items[j]['evidence'][kind]])
            gaps.append(abs(n - target) / max(target, 1))
    out = []
    for r in records:
        other = 'prior' if r['variant'] == 'current' else 'current'
        if (r['idx'], other) not in choice:
            continue
        j, passages = choice[r['idx'], other]
        r = dict(r, donor_idx=j)
        r['evidence'] = dict(r['evidence'], unrel_oth=passages)
        out.append(r)
    Path(args.out).write_text(''.join(json.dumps(r) + '\n' for r in out))
    gaps.sort()
    print(json.dumps(dict(queries=len(out), median_rel_length_gap=gaps[len(gaps) // 2],
                          p95_rel_length_gap=gaps[int(.95 * len(gaps))])))


if __name__ == '__main__':
    main()
