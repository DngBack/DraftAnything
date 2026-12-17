"""Build a crossed year-label and passage-order diagnostic, retaining answer content.
Run from bio-cl. Score using eval_mcq.py --conditions both.
Swapped labels are counterfactual metadata. Dates inside passage prose remain unchanged.
This diagnostic measures sensitivity to metadata, subject to that residual cue.
"""
import argparse
import copy
import json
import re
from pathlib import Path
from splits import record_split, guideline_components


def controls(record):
    old, new = record['year_prior'], record['year_current']
    if old == new or not old or not new or not record.get('hist_valid', True):
        return []
    target = new if record['variant'] == 'current' else old
    pattern = rf'(?<!\d){target}(?!\d)'
    # Ambiguous temporal anchors require manual inspection, not automatic substitution.
    if len(re.findall(pattern, record['question'])) != 1:
        return []
    if not record['evidence']['prior'] or not record['evidence']['current']:
        return []
    out = []
    for mapping in ('original', 'swapped'):
        for order in ('prior-first', 'current-first'):
            r = copy.deepcopy(record)
            r.update(source_idx=record['idx'], year_mapping=mapping, passage_order=order)
            if mapping == 'swapped':
                r['question'] = re.sub(pattern, str(old if target == new else new), r['question'])
                for kind, year in [('prior', new), ('current', old)]:
                    for passage in r['evidence'][kind]:
                        passage['year'] = year
            kinds = ('prior','current') if order == 'prior-first' else ('current','prior')
            r['evidence']['both'] = [p for kind in kinds for p in r['evidence'][kind]]
            # Gold/roles refer to original recommendation content, regardless of synthetic year.
            r['idx'] = 4*record['idx'] + 2*(mapping == 'swapped') + (order == 'current-first')
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data',default='data/processed/tempomed_conditions.jsonl')
    ap.add_argument('--support',default='results/support_qwen3_32b.jsonl')
    ap.add_argument('--split-scheme', choices=['pmid','component'], default='component')
    ap.add_argument('--out',default='data/processed/version_controls.jsonl')
    args=ap.parse_args()
    sup={r['idx']:r for r in map(json.loads,open(args.support))}
    all_records=list(map(json.loads,open(args.data)))
    components=guideline_components(all_records)
    records=[r | {'component':components[r['idx']]} for r in all_records]
    records=[r for r in records if record_split(r,args.split_scheme)=='test'
             and sup[r['idx']]['cur_supported']>=.5 and sup[r['idx']]['prior_supported']>=.5]
    generated=[x for r in records for x in controls(r)]
    Path(args.out).write_text(''.join(json.dumps(r)+'\n' for r in generated))
    print(json.dumps(dict(eligible_queries=len(records),included_queries=len(generated)//4,
                         output_rows=len(generated),source_items=len({r['source_idx'] for r in generated}))))

if __name__=='__main__': main()
