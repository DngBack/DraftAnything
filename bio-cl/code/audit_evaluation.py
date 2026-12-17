"""Retrospective split and cluster audit. Run from bio-cl, without GPUs."""
import argparse
import json
from pathlib import Path
import numpy as np
from make_tables import ALPHAS, DM, MODELS, TEMPO, SUPPORT, load_meta, load_results, mean_acc, predict
from splits import guideline_components, record_split


def paired_cluster(a, b, groups, draws=20000, seed=2027):
    if a.keys() != b.keys():
        raise ValueError('Methods must have identical coverage')
    names = sorted({groups[i] for i, _ in a})
    index = {g: j for j, g in enumerate(names)}
    sums = np.zeros((len(names), 2))
    counts = np.zeros_like(sums)
    for k in sorted(a):
        i, v = k
        j, c = index[groups[i]], int(v == 'historical')
        sums[j, c] += int(a[k][0]) - int(b[k][0])
        counts[j, c] += 1
    if (counts.sum(axis=0) == 0).any():
        raise ValueError('Both query variants are required')
    delta = (sums.sum(axis=0) / counts.sum(axis=0)).mean()
    weights = .5 * (sums / counts.sum(axis=0)).sum(axis=1)
    rng = np.random.default_rng(seed)
    boot, null = [], []
    for start in range(0, draws, 1000):
        n = min(1000, draws-start)
        chosen = rng.integers(len(names), size=(n, len(names)))
        den = counts[chosen].sum(axis=1)
        valid = (den > 0).all(axis=1)
        boot.extend((sums[chosen].sum(axis=1)[valid] / den[valid]).mean(axis=1))
        null.extend(rng.choice([-1, 1], size=(n, len(names))) @ weights)
    lo, hi = np.quantile(boot, [.025, .975])
    p = (1 + np.count_nonzero(np.abs(null) >= abs(delta)-1e-12)) / (draws+1)
    macro = np.nanmean(np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts>0), axis=1).mean()
    return dict(delta=float(delta), ci=[float(lo),float(hi)], p=float(p),
                macro_delta=float(macro), clusters=len(names), queries=len(a))


def holm(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted, previous = [0.] * len(values), 0.
    for rank, i in enumerate(order):
        previous = max(previous, min(1., values[i]*(len(values)-rank)))
        adjusted[i] = previous
    return adjusted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resamples', type=int, default=20000)
    ap.add_argument('--split-scheme', choices=['pmid', 'component'], default='pmid')
    args = ap.parse_args()
    meta = load_meta(TEMPO)
    records = [r for (_,v),r in meta.items() if v == 'current']
    components = guideline_components(records)
    current = {r['idx']:r['pmid_current'] for r in records}
    manifest = [{k:r[k] for k in ('idx','pmid_current','pmid_prior')} |
                dict(split=record_split(r), component=components[r['idx']],
                     component_split=record_split({'pmid_current':components[r['idx']]}),
                     legacy_freeform_split=record_split(r,'legacy-evidence')) for r in records]
    Path('data/processed/split_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    splits = {}
    for r in records:
        r['component']=components[r['idx']]
    for scheme in ('pmid','legacy-evidence','component'):
        by = {s:[r for r in records if record_split(r,scheme)==s] for s in ('dev','test')}
        cur = {s:{r['pmid_current'] for r in rs} for s,rs in by.items()}
        allp = {s:{r[k] for r in rs for k in ('pmid_current','pmid_prior')} for s,rs in by.items()}
        comps = {s:{components[r['idx']] for r in rs} for s,rs in by.items()}
        splits[scheme] = dict(items={s:len(rs) for s,rs in by.items()},shared_current_pmids=len(cur['dev']&cur['test']),
                             shared_any_pmids=len(allp['dev']&allp['test']),shared_components=len(comps['dev']&comps['test']))
    sup = {r['idx']:r for r in map(json.loads,open(SUPPORT))}
    answerable = lambda i: sup[i]['cur_supported']>=.5 and sup[i]['prior_supported']>=.5
    dm = load_meta('data/processed/driftmed_versioned.jsonl')
    dg = {i:r['pmid_current'] for (i,_),r in dm.items()}
    suffix = '_component' if args.split_scheme == 'component' else ''
    if args.split_scheme == 'component':
        # Use connected-component IDs only for membership, preserving original cluster IDs.
        meta = {k: r | {'pmid_current':components[r['idx']]} for k,r in meta.items()}
    rows = []
    for dataset,models,metadata,keep,groups,cgroups in [
            ('TempoMed',MODELS,meta,lambda i:True,current,components),
            ('TempoMed answerable',MODELS,meta,answerable,current,components),
            ('DriftMed-Versioned',DM,dm,lambda i:True,dg,dg)]:
        for path,model in models:
            d = load_results(path,metadata)
            alpha = {m:max(ALPHAS,key=lambda a:mean_acc(predict(d,metadata,m,a,'dev',keep))) for m in ('cad','rcd','rcd_both')}
            pick = max(('rcd','rcd_both'),key=lambda m:mean_acc(predict(d,metadata,m,alpha[m],'dev',keep)))
            pred = {m:predict(d,metadata,m,alpha.get(m,0),'test',keep) for m in ('both','route','cad',pick)}
            for base in ('both','route','cad'):
                rows.append(dict(dataset=dataset,model=model,baseline=base,positive=pick,alpha=alpha[pick],
                                 baseline_alpha=alpha.get(base,0),**paired_cluster(pred[pick],pred[base],groups,args.resamples),
                                 component_sensitivity=paired_cluster(pred[pick],pred[base],cgroups,args.resamples)))
    for r,p,cp in zip(rows,holm([r['p'] for r in rows]),holm([r['component_sensitivity']['p'] for r in rows])):
        r['p_holm']=p
        r['component_sensitivity']['p_holm']=cp
    Path(f'results/evaluation_audit{suffix}.json').write_text(json.dumps(dict(split_scheme=args.split_scheme,resamples=args.resamples,seed=2027,split_audit=splits,comparisons=rows),indent=2)+'\n')
    lines = ['# Evaluation audit','',f'Retrospective analysis with {args.split_scheme} dev/test membership and hyperparameters reselected on its dev set. Score averages current and historical accuracy.',
             'Bootstrap resamples whole guidelines. Randomization swaps method identities jointly within each guideline. Holm covers all 63 comparisons.',
             'Component sensitivity groups connected current/prior PMID chains. Cluster inference alone does not repair dev/test overlap. The component split additionally isolates all linked guideline versions before retuning.','','## Split audit','','```json',json.dumps(splits,indent=2),'```','',
             '## RCD versus CAD','','| Testbed | Model | Gain (pp) | 95% cluster CI | p | Holm p | Component Holm p | Groups |','|---|---|---:|---|---:|---:|---:|---:|']
    tex = [r'\begin{table*}[t]\centering\small',r'\begin{tabular}{llrrrr}',r'\toprule',r'Testbed & Model & Gain (pp) & 95\% cluster CI & Holm $p$ & Component Holm $p$ \\',r'\midrule']
    for r in rows:
        if r['baseline']!='cad': continue
        lo,hi=[100*x for x in r['ci']]
        cells=[r['dataset'],r['model'],f"{100*r['delta']:.2f}",f'[{lo:.2f}, {hi:.2f}]',f"{r['p_holm']:.3g}",f"{r['component_sensitivity']['p_holm']:.3g}"]
        lines.append('| '+' | '.join(cells[:4]+[f"{r['p']:.3g}"]+cells[4:]+[str(r['clusters'])])+' |')
        tex.append(' & '.join(cells)+r' \\')
    tex += [r'\bottomrule',r'\end{tabular}',r'\caption{Retrospective cluster analysis of RCD versus CAD with '+args.split_scheme+r' dev/test membership. Gains use dev-selected hyperparameters. Intervals use '+str(args.resamples)+r' guideline bootstrap samples. Two-sided paired randomization tests swap methods within guidelines. Holm adjustment covers all 63 RCD comparisons against both-version prompting, routing and CAD. Component sensitivity groups connected current/prior guideline chains. The answerable subset overlaps the full test set.}',r'\label{tab:cluster'+suffix+'}',r'\end{table*}']
    Path(f'results/EVALUATION_AUDIT{suffix.upper()}.md').write_text('\n'.join(lines)+'\n')
    Path(f'paper/generated/cluster_audit{suffix}.tex').write_text('\n'.join(tex)+'\n')
    print(json.dumps(splits,indent=2))
    print('Wrote audit, manifest and appendix table')

if __name__=='__main__': main()
