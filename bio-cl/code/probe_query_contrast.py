"""DEV-only pilot. Three-fold grouped CV within component dev, never scoring test."""
import hashlib
import json
from pathlib import Path
import numpy as np
from make_tables import ALPHAS, MODELS, TEMPO, load_meta, load_results
from splits import guideline_components, split_of

BETAS=[0,.25,.5,1,2,4,8]


def contrast(pos,negative,opposite_query,a,b):
    return (1+a+b)*pos-a*negative-b*opposite_query


def main():
    meta=load_meta(TEMPO)
    comps=guideline_components(list(meta.values()))
    report=[]
    grids={'route':[(0,0,'target')], 'cad':[(a,0,'target') for a in ALPHAS],
           'rcd':[(a,0,p) for p in ('target','both') for a in ALPHAS],
           'question_only':[(0,b,'both') for b in BETAS],
           'evidence_and_question':[(a,b,p) for p in ('target','both') for a in ALPHAS for b in BETAS]}
    for path,name in MODELS:
        d=load_results(path,meta)
        rows=[]
        for (i,v),r in sorted(meta.items()):
            if split_of(comps[i])!='dev' or not r.get('hist_valid',True):continue
            ov='historical' if v=='current' else 'current'
            if not meta[(i,ov)].get('hist_valid',True):continue
            if r['options']!=meta[(i,ov)]['options']:raise ValueError('Option mismatch')
            tgt,oth=('current','prior') if v=='current' else ('prior','current')
            keys=[(i,v,tgt),(i,v,oth),(i,v,'closed'),(i,v,'both'),(i,ov,tgt),(i,ov,'both')]
            if not all(k in d for k in keys):continue
            letters=sorted(r['options'])
            lp=[np.log(np.maximum([d[k]['prob'][l] for l in letters],1e-12)) for k in keys]
            fold=int(hashlib.sha256(comps[i].encode()).hexdigest(),16)%3
            rows.append((lp,letters.index(r['gold']),fold,i))
        lp=np.array([r[0] for r in rows]); gold=np.array([r[1] for r in rows]); folds=np.array([r[2] for r in rows])
        result=dict(model=name,queries=len(rows),items=len({r[3] for r in rows}),components=len({comps[r[3]] for r in rows}),methods={})
        for method,grid in grids.items():
            correct=[]
            for a,b,p in grid:
                pos=lp[:,0 if p=='target' else 3]
                neg=lp[:,2 if method=='cad' else 1]
                oq=lp[:,4 if p=='target' else 5]
                correct.append(contrast(pos,neg,oq,a,b).argmax(axis=1)==gold)
            correct=np.array(correct);held=np.zeros(len(rows),dtype=bool);selected=[]
            for f in range(3):
                train,valid=folds!=f,folds==f
                if not train.any() or not valid.any():raise ValueError('Empty fold')
                best=correct[:,train].mean(axis=1).argmax();held[valid]=correct[best,valid]
                selected.append(dict(fold=f,alpha=grid[best][0],beta=grid[best][1],positive=grid[best][2]))
            result['methods'][method]=dict(cv_accuracy=float(held.mean()),selected=selected)
        report.append(result)
    Path('results/query_contrast_dev_probe.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# Query contrast development pilot','','Three-fold grouped CV within component DEV only. Test is never scored.',
           'Only matched, valid current/historical queries are included. Grids differ in size and dev is small.',
           'Exploratory estimates guide method development and do not establish superiority or novelty.','',
           '| Model | Items | Route | CAD | RCD | Question only | Evidence + question |','|---|---:|---:|---:|---:|---:|---:|']
    for r in report:
        cells=[r['model'],str(r['items'])]+[f"{100*r['methods'][m]['cv_accuracy']:.1f}" for m in grids]
        lines.append('| '+' | '.join(cells)+' |')
    Path('results/QUERY_CONTRAST_DEV_PROBE.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

if __name__=='__main__':main()
