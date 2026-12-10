"""Aligned Vietnamese metrics and paired writer-cluster differences.

Input JSONL rows: sample_id, writer, reference, prediction. Match reference and
writer exactly across arms; never treat glyphs or seeds as independent writers.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import unicodedata as ud

import numpy as np
from research.longtail.evaluate import alignment
from research.glyph_resolution.prepare import write

TONE = {'\u0300','\u0301','\u0309','\u0303','\u0323'}
SHAPE = {'\u0302','\u0306','\u031b'}


def plain(text):
    return ''.join(c for c in ud.normalize('NFD',text.replace('đ','d').replace('Đ','D')) if not ud.combining(c))


def roles(c):
    if c is None:return None
    parts=ud.normalize('NFD',c)
    return (parts[0].lower(), ''.join(x for x in parts if x in SHAPE),
            ''.join(x for x in parts if x in TONE))


def accented(c):
    return c is not None and (any(ud.combining(x) for x in ud.normalize('NFD',c)) or c in 'đĐ')


def stacked(c):
    if c is None:return False
    r=roles(c)
    return bool(r[1] and r[2])


def score(rows, targets=None):
    references,predictions,correct,confusion=Counter(),Counter(),Counter(),Counter()
    errors=plain_errors=tone_errors=shape_errors=stacked_correct=stacked_count=vowel_count=0
    for row in rows:
        a,b=row['reference'],row['prediction']
        references.update(a);predictions.update(b)
        plain_errors+=sum(x!=y for x,y in alignment(plain(a),plain(b)))
        for x,y in alignment(a,b):
            errors+=x!=y
            if x==y:correct[x]+=1
            else:confusion[(x or '<ins>',y or '<del>')]+=1
            rx,ry=roles(x),roles(y)
            vx=rx is not None and rx[0] in 'aeiouy'
            vy=ry is not None and ry[0] in 'aeiouy'
            vowel_count+=vx
            # Unconditional alignment: missing/extra vowels count as role errors;
            # matched vowels compare role labels even if bases/cases differ.
            if vx or vy:
                tone_errors+=not(vx and vy) or rx[2]!=ry[2]
                shape_errors+=not(vx and vy) or rx[1]!=ry[1]
            if stacked(x):
                stacked_count+=1;stacked_correct+=x==y
    if targets is None:targets=sorted(c for c in references.keys()|predictions.keys() if accented(c))
    per={c:dict(reference=references[c],predicted=predictions[c],correct=correct[c],
                f1=2*correct[c]/(references[c]+predictions[c]) if references[c]+predictions[c] else None)
         for c in targets}
    supported=[v['f1'] for v in per.values() if v['reference']>0]
    n=sum(references.values())
    return dict(samples=len(rows),reference_characters=n,cer=errors/n if n else None,
                cer_without_diacritics=plain_errors/sum(len(plain(r['reference'])) for r in rows) if n else None,
                tone_error_rate=tone_errors/vowel_count if vowel_count else None,
                vowel_shape_error_rate=shape_errors/vowel_count if vowel_count else None,
                reference_vowels=vowel_count,tone_errors=tone_errors,vowel_shape_errors=shape_errors,
                macro_f1_accented=sum(supported)/len(supported) if supported else None,
                macro_inventory=[c for c in targets if references[c]>0],per_character=per,
                stacked_accuracy=stacked_correct/stacked_count if stacked_count else None,
                stacked_reference_characters=stacked_count,
                confusion=[dict(reference=a,prediction=b,count=v) for (a,b),v in confusion.most_common()])


def read(path):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:raise ValueError('Empty evaluation')
    ids=set()
    for r in rows:
        if r['sample_id'] in ids:raise ValueError('Duplicate sample ID')
        ids.add(r['sample_id'])
        for key in ('reference','prediction'):
            if not isinstance(r[key],str):raise ValueError('Transcripts must be strings')
            r[key]=ud.normalize('NFC',r[key])
        if not r['reference']:raise ValueError('Empty reference')
    return rows


def paired(a,b,repeats=1000,seed=742):
    if repeats<1:raise ValueError('Positive bootstrap repeats required')
    aa={r['sample_id']:r for r in a};bb={r['sample_id']:r for r in b}
    if len(aa)!=len(a) or len(bb)!=len(b) or aa.keys()!=bb.keys():raise ValueError('Sample IDs must match uniquely')
    clusters=defaultdict(list)
    for key,r in aa.items():
        if (r['reference'],r['writer'])!=(bb[key]['reference'],bb[key]['writer']):
            raise ValueError('Reference/writer mismatch')
        clusters[r['writer']].append(key)
    targets=sorted({c for r in a for c in r['reference'] if accented(c)})
    ma,mb=score(a,targets),score(b,targets)
    keys=['cer','cer_without_diacritics','tone_error_rate','vowel_shape_error_rate','macro_f1_accented','stacked_accuracy']
    delta={k:mb[k]-ma[k] if ma[k] is not None and mb[k] is not None else None for k in keys}
    if any(not isinstance(w,str) or not w for w in clusters) or len(clusters)<2:
        return dict(delta_b_minus_a=delta,ci=None,limitation='Unknown or fewer than two writer clusters; no population CI')
    rng=random.Random(seed);draws=defaultdict(list);names=sorted(clusters)
    for _ in range(repeats):
        ids=[i for w in rng.choices(names,k=len(names)) for i in clusters[w]]
        sa,sb=score([aa[i] for i in ids],targets),score([bb[i] for i in ids],targets)
        for k in keys:
            # Fixed macro inventory: skip draws missing any originally scored class.
            valid=k!='macro_f1_accented' or all(sa['per_character'][c]['reference']>0 and sb['per_character'][c]['reference']>0 for c in targets)
            if valid and sa[k] is not None and sb[k] is not None:draws[k].append(sb[k]-sa[k])
    return dict(delta_b_minus_a=delta,writer_clusters=len(names),repeats=repeats,seed=seed,
                ci={k:dict(percentile_95=np.percentile(v,[2.5,97.5]).tolist(),valid_draws=len(v)) for k,v in draws.items()},
                limitation='Paired writer percentile intervals, one seed at a time; descriptive intervals, no multiple-comparison significance claim')


def grouped_metrics(rows, protocol):
    """Reference-group alignment counts; inserted symbols use predicted group."""
    result={}
    for family in ('frequency_groups','structure_groups'):
        mapping=protocol[family];groups=defaultdict(Counter)
        for row in rows:
            for x,y in alignment(row['reference'],row['prediction']):
                group=mapping.get(x if x is not None else y,'unsupported')
                counts=groups[group]
                counts['reference_characters']+=x is not None
                counts['predicted_aligned_characters']+=y is not None
                counts['correct']+=x==y
                counts['errors']+=x!=y
                counts['insertions']+=x is None
                counts['deletions']+=y is None
        result[family]={name:{**counts,'aligned_error_rate':counts['errors']/counts['reference_characters']
                             if counts['reference_characters'] else None}
                        for name,counts in groups.items()}
    hard={tuple(sorted(p)) for p in protocol['hard_pairs']['pairs']}
    confusion=Counter(tuple(sorted((x,y))) for row in rows for x,y in alignment(row['reference'],row['prediction'])
                      if x is not None and y is not None and x!=y and tuple(sorted((x,y))) in hard)
    result['fixed_hard_pair_confusions']=[dict(pair=list(pair),count=n) for pair,n in confusion.most_common()]
    result['definition']='Reference-assigned glyph groups; insertions assigned by predicted glyph; aligned error/reference count includes insertion and deletion, may exceed 1.'
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--compare',type=Path)
    p.add_argument('--protocol',type=Path,help='Frozen train-derived frequency, structure and hard-pair groups')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--evaluator-id',required=True)
    p.add_argument('--repeats',type=int,default=1000)
    a=p.parse_args();rows=read(a.predictions)
    result=dict(evaluator_id=a.evaluator_id,metrics=score(rows),
                rules='NFC; Levenshtein full-character alignment; strip all NFD marks and map Đ/đ to D/d for plain CER. Tone/shape denominator=all reference vowels; insertions/deletions included. Macro inventory=accented reference-supported codepoints, Đ/đ included; predicted-only classes reported, insertions affect their own supported class F1 and CER. No style metric inferred from transcription.')
    if a.protocol:result['groups']=grouped_metrics(rows,json.loads(a.protocol.read_text()))
    if a.compare:result['paired']=paired(rows,read(a.compare),a.repeats)
    write(a.output,result)
