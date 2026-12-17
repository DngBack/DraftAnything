"""Counterfactual source-swap training data. Run from bio-cl.

From TempoMed items in the component DEVELOPMENT split only, create multiple-choice examples whose
correct answer is determined by the requested date: both query types x original/swapped date labels
x both passage orders (both versions in context), plus the queried version alone. Under swapped
labels each version carries the other's year and the question asks for the other year, so the model
can only be right if it reads which passages match the requested date. Output: chat examples with
the gold letter as the assistant turn.
"""
import argparse
import copy
import json
import re
import sys

sys.path.insert(0, 'code')
from eval_mcq import SYSTEM, build_user  # noqa: E402
from splits import guideline_components, split_of  # noqa: E402


def swapped(rec, variant_rec):
    old, new = rec['year_prior'], rec['year_current']
    r = copy.deepcopy(variant_rec)
    target = new if r['variant'] == 'current' else old
    pat = rf'(?<!\d){target}(?!\d)'
    if len(re.findall(pat, r['question'])) != 1:
        return None
    r['question'] = re.sub(pat, str(old if target == new else new), r['question'])
    for kind, year in (('prior', new), ('current', old)):
        for p in r['evidence'][kind]:
            p['year'] = year
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/processed/tempomed_conditions.jsonl')
    ap.add_argument('--out', default='data/train/swap_train.jsonl')
    args = ap.parse_args()
    recs = list(map(json.loads, open(args.data)))
    groups = guideline_components(recs)
    meta = {(r['idx'], r['variant']): r for r in recs}
    out = []
    for (i, v), r in meta.items():
        if split_of(groups[i]) != 'dev' or (v == 'historical' and not r['hist_valid']):
            continue
        if not r['evidence']['prior'] or not r['evidence']['current']:
            continue
        for mapping in ('original', 'swapped'):
            x = r if mapping == 'original' else swapped(meta[i, 'current'], r)
            if x is None:
                continue
            tgt = 'current' if v == 'current' else 'prior'
            ctxs = {'both_pf': x['evidence']['prior'] + x['evidence']['current'],
                    'both_cf': x['evidence']['current'] + x['evidence']['prior'],
                    'target': x['evidence'][tgt]}
            for name, ev in ctxs.items():
                y = copy.deepcopy(x)
                y['evidence']['ctx'] = ev
                msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': build_user(y, 'ctx')},
                        {'role': 'assistant', 'content': x['gold']}]
                out.append(dict(messages=msgs, idx=i, variant=v, mapping=mapping, ctx=name))
    import os
    os.makedirs('data/train', exist_ok=True)
    with open(args.out, 'w') as f:
        for e in out:
            f.write(json.dumps(e) + '\n')
    print(len(out), 'examples from', len({e['idx'] for e in out}), 'items')


if __name__ == '__main__':
    main()
