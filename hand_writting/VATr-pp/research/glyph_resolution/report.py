"""Summarize completed pilot runs, with explicit engineering validity checks."""
import argparse
import csv
import json
from pathlib import Path

from research.glyph_resolution.evaluate import score
from research.glyph_resolution.prepare import write, sha


def report(root):
    plan=json.loads((root/'plan.json').read_text())
    status=json.loads((root/'status.json').read_text())
    rows=[];traces={};hashes={};reference_hashes=set()
    for trial in status['trials']:
        folder=Path(trial['output'])
        if trial['state']!='completed':continue
        config=json.loads((folder/'config.json').read_text())
        stats=config['initialization']['glyph_statistics']
        if plan.get('matrix','resolution')=='encoder':
            # Aligned arms differ by design: the loaded encoder must equal its alignment record.
            aligned=config['initialization']['glyph_projection'].get('alignment',{})
            hashes.setdefault((trial['seed'],trial['arm']),set()).update({stats['projection_sha256'],aligned.get('encoder_sha256')})
        else:
            hashes.setdefault(trial['seed'],set()).add(stats['projection_sha256'])
        traces.setdefault(trial['seed'],set()).add(sha(folder/'training_inputs.jsonl'))
        benchmark_dir=folder/'expanded' if config.get('expanded_benchmark') else folder
        reference_hashes.add(sha(benchmark_dir/'benchmark_references.json'))
        curve=[]
        for path in sorted(benchmark_dir.glob('benchmark_*.json')):
            if path.stem=='benchmark_references':continue
            data=json.loads(path.read_text())
            if 'step' not in data:continue
            curve.append(dict(step=data['step'],cer=data['guidance_ocr_cer']))
        final=json.loads((benchmark_dir/f"benchmark_{plan['steps']:06d}.json").read_text())
        predictions=[dict(sample_id=f"w{r['writer']}:p{i}",**r) for i,r in enumerate(final['predictions'])]
        metrics=score(predictions)
        (folder/'dev_predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in predictions))
        write(folder/'dev_component_metrics.json',dict(evaluator='frozen supervisor OCR proxy; fixed development panel',metrics=metrics))
        profile=json.loads((folder/'profile.json').read_text())
        rows.append(dict(arm=trial['arm'],encoder=trial.get('encoder','linear'),seed=trial['seed'],dev_proxy_cer=metrics['cer'],
                         dev_proxy_plain_cer=metrics['cer_without_diacritics'],dev_proxy_tone_error=metrics['tone_error_rate'],
                         dev_proxy_macro_f1=metrics['macro_f1_accented'],dev_proxy_stacked_accuracy=metrics['stacked_accuracy'],
                         trainable_G=stats['trainable_parameters'],projection_parameters=stats['projection_parameters'],
                         input_mean=stats['input_mean'],input_norm=stats['input_norm_mean'],embedding_norm=stats['embedding_norm_mean'],
                         seconds=profile['seconds_this_invocation'],peak_allocated_bytes=profile.get('peak_allocated_bytes'),
                         peak_reserved_bytes=profile.get('peak_reserved_bytes'),curve=curve))
    checks=dict(completed=len(rows),planned=len(plan['trials']),
                identical_projection_per_seed=all(len(v)==1 for v in hashes.values()) if rows else None,
                identical_training_inputs_per_seed=all(len(v)==1 for v in traces.values()) if rows else None,
                identical_dev_references=len(reference_hashes)==1 if rows else None,
                identical_trainable_G=all(len({r['trainable_G'] for r in rows if r.get('encoder')==e})==1 for e in {r.get('encoder') for r in rows}) if rows else None,
                source_unchanged=sha(plan['source'])==plan['source_sha256'])
    write(root/'pilot_report.json',dict(state=status['state'],checks=checks,rows=rows,
                                      limitation='Development supervisor OCR proxy; fixed-budget pilot does not establish natural-test quality or causality; inspect convergence before confirmation'))
    if rows:
        with (root/'pilot_table.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=[k for k in rows[0] if k!='curve']);writer.writeheader()
            writer.writerows({k:v for k,v in r.items() if k!='curve'} for r in rows)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4.5))
        for row in rows:
            ax.plot([r['step'] for r in row['curve']],[r['cer'] for r in row['curve']],marker='o',label=f"{row['arm']} / {row['seed']}")
        ax.set(xlabel='Outer update',ylabel='Development supervisor OCR CER',title='Feasibility pilot — fixed development prompts')
        ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
        fig.savefig(root/'dev_curves.png',dpi=160);plt.close(fig)
    return rows,checks


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    a=p.parse_args();rows,checks=report(a.runs);print(json.dumps(checks,indent=2))
