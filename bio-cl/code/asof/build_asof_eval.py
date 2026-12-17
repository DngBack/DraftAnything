"""Convert verified generated items into eval_mcq records for all domains. Run from bio-cl:
  python code/asof/build_asof_eval.py data/asof/*_verified.jsonl --out data/asof/asof_eval.jsonl

Each item yields a current (new-version) and a historical (old-version) query with identical
scenario, options and evidence. Records carry evidence for: closed (none), prior (old version),
current (new version), both (old then new), both_rev (new then old), unrel_oth (length-matched
excerpts from another item of the same domain, labelled like the replaced version), and a
label-swapped copy of each query (mapping='swapped': each version carries the other's date and the
query asks for the other date, so the correct content is unchanged).
"""
import argparse
import hashlib
import json
import random
from datetime import date

LETTERS = 'ABCD'


def h(*xs):
    return int(hashlib.md5('|'.join(map(str, xs)).encode()).hexdigest(), 16)


def long_date(iso):
    d = date.fromisoformat(iso)
    return d.strftime('%B %-d, %Y')


def item_view(r):
    c, it = r['source'], r['item']
    dom = c['domain']
    if dom == 'law':
        def ctx(full, changed):
            idx = [k for k, p in enumerate(full) if any(p in ch or ch in p for ch in changed)]
            lo, hi = (max(0, min(idx) - 1), min(len(full), max(idx) + 2)) if idx else (0, min(len(full), 4))
            return ' '.join(full[lo:hi])[:3000]
        ev_old = [dict(text=ctx(c['old_full'], c['old_changed']))]
        ev_new = [dict(text=ctx(c['new_full'], c['new_changed']))]
        as_old, as_new = long_date(c['date_old']), long_date(c['date_new'])
        lab = lambda d: f"text in effect on {d}"
        group = f"law:{c['title']}:{c['part']}"
        uid = f"law:{c['title']}:{c['section']}:{c['date_new']}"
    elif dom == 'medicine':
        ev_old = [dict(text=p['text']) for p in c['evidence_old']]
        ev_new = [dict(text=p['text']) for p in c['evidence_new']]
        as_old, as_new = f"December 31, {c['date_old']}", f"December 31, {c['date_new']}"
        lab = lambda d: f"guideline version in effect on {d}"
        group = f"med:{c['pmid_current']}"
        uid = f"med:{c['idx']}"
    else:
        ev_old, ev_new = [dict(text=c['old_text'])], [dict(text=c['new_text'])]
        as_old, as_new = f"{long_date(c['date_old'])} (Python {c['ver_old']})", f"{long_date(c['date_new'])} (Python {c['ver_new']})"
        lab = lambda d: f"documentation in effect on {d}"
        group = f"sw:{c['module']}"
        uid = f"sw:{c['object']}:{c['ver_new']}"
    return dict(dom=dom, it=it, ev_old=ev_old, ev_new=ev_new, as_old=as_old, as_new=as_new, lab=lab, group=group, uid=uid,
                year_old=int((c['date_old'])[:4]), year_new=int((c['date_new'])[:4]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+')
    ap.add_argument('--out', default='data/asof/asof_eval.jsonl')
    args = ap.parse_args()
    views = []
    for p in args.inputs:
        for r in map(json.loads, open(p)):
            if r.get('ok') and r.get('verify') and r['verify'].get('pass'):
                views.append(item_view(r))
    by_dom = {}
    for k, v in enumerate(views):
        v['idx'] = k
        by_dom.setdefault(v['dom'], []).append(v)
    out = []
    for v in views:
        it = v['it']
        texts = [it['answer_new'], it['answer_old'], it['distractor_1'], it['distractor_2']]
        roles = ['cur', 'prior', 'distractor', 'distractor']
        order = sorted(range(4), key=lambda k: h(v['uid'], 'shuffle', k))
        options = {LETTERS[j]: texts[k] for j, k in enumerate(order)}
        role = {LETTERS[j]: roles[k] for j, k in enumerate(order)}
        options['E'], role['E'] = 'I do not know', 'idk'
        cur_letter = next(L for L, x in role.items() if x == 'cur')
        prior_letter = next(L for L, x in role.items() if x == 'prior')
        # unrelated negative: same-domain item from another group with closest evidence length
        pool = [u for u in by_dom[v['dom']] if u['group'] != v['group']]
        def unrel(kind):
            tgt = sum(len(p['text']) for p in v[kind])
            u = min(pool, key=lambda u: (abs(sum(len(p['text']) for p in u[kind]) - tgt), h(v['uid'], u['uid'])))
            return [dict(text=p['text']) for p in u[kind]]
        un_old, un_new = unrel('ev_old'), unrel('ev_new')
        for mapping in ('original', 'swapped'):
            d_old, d_new = (v['as_old'], v['as_new']) if mapping == 'original' else (v['as_new'], v['as_old'])
            E_old = [dict(p, label=v['lab'](d_old)) for p in v['ev_old']]
            E_new = [dict(p, label=v['lab'](d_new)) for p in v['ev_new']]
            for variant, asof, gold in (('current', d_new, cur_letter), ('historical', d_old, prior_letter)):
                q = it['scenario'].strip() + '\n\n' + it['question'].replace('{AS_OF}', asof)
                other = E_old if variant == 'current' else E_new
                un = un_old if variant == 'current' else un_new
                out.append(dict(idx=v['idx'] * 2 + (mapping == 'swapped'), item=v['idx'], uid=v['uid'], domain=v['dom'],
                                group=v['group'], mapping=mapping, variant=variant, question=q, options=options, role=role,
                                gold=gold, cur_letter=cur_letter, prior_letter=prior_letter,
                                year_current=v['year_new'], year_prior=v['year_old'], hist_valid=True,
                                pmid_current=v['group'], pmid_prior=v['group'],
                                evidence=dict(closed=[], prior=E_old, current=E_new, both=E_old + E_new, both_rev=E_new + E_old,
                                              unrel_oth=[dict(p, label=other[0]['label']) for p in un])))
    with open(args.out, 'w') as f:
        for r in out:
            f.write(json.dumps(r) + '\n')
    from collections import Counter
    print(len(views), 'items', len(out), 'records', Counter(v['dom'] for v in views))


if __name__ == '__main__':
    main()
