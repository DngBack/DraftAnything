"""Testbed statistics table. Run from bio-cl: python code/asof/testbed_stats.py"""
import json
from pathlib import Path

rows = []
for dom, gen, ver, ev in (('Medicine', 'med_generated', 'med_verified', 'asof_eval_v1'),
                          ('Software', 'software_generated', 'software_verified', 'asof_eval_v1'),
                          ('Law', 'law_generated', 'law_verified', 'asof_eval_law')):
    g, v = Path(f'data/asof/{gen}.jsonl'), Path(f'data/asof/{ver}.jsonl')
    if not v.exists():
        continue
    G = [json.loads(l) for l in open(g)]
    V = [json.loads(l) for l in open(v)]
    ok = [r for r in V if r.get('verify') and r['verify'].get('pass')]
    key = {'Medicine': 'medicine', 'Software': 'software', 'Law': 'law'}[dom]
    E = [json.loads(l) for l in open(f'data/asof/{ev}.jsonl')]
    E = [r for r in E if r['domain'] == key and r['mapping'] == 'original' and r['variant'] == 'current']
    yrs = [r['year_prior'] for r in E] + [r['year_current'] for r in E]
    gaps = sorted(r['year_current'] - r['year_prior'] for r in E)
    rows.append(f"{dom} & {len(G)} & {sum(r['ok'] for r in G)} & {len(ok)} & {len({r['group'] for r in E})} & {min(yrs)}--{max(yrs)} & {gaps[len(gaps)//2]} \\\\")
L = [r'\begin{table}[t]\centering\small', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{lrrrrrr}', r'\toprule',
     r'Domain & Candidates & Generated & Verified & Groups & Years & Gap (y) \\', r'\midrule'] + rows + [
     r'\bottomrule\end{tabular}',
     r'\caption{Symmetric testbed. Candidates: authentic version pairs; Generated: valid items from the generator; Verified: items whose answers are supported by their own version only and matched in length; Groups: documents (guideline lineages, documentation modules, regulation parts) used for splitting and clustering; Gap: median years between versions.}',
     r'\label{tab:testbed}\end{table}']
Path('neurips/generated/testbed.tex').write_text('\n'.join(L) + '\n')
print('\n'.join(rows))
