"""Appendix table: temporal-direction AUC and answer-formation layer per model. Run from bio-cl."""
import json
from pathlib import Path

NAMES = [('qwen3_4b', 'Qwen3-4B'), ('qwen3_8b', 'Qwen3-8B'), ('qwen3_14b', 'Qwen3-14B'), ('olmo2_7b', 'OLMo-2-7B'), ('llama31_8b', 'Llama-3.1-8B')]
rows = []
for t, name in NAMES:
    f = Path(f'results/mech/steer_{t}_both.json')
    if not f.exists():
        continue
    a = {int(k): v for k, v in json.loads(f.read_text())['probe_auc'].items()}
    L = len(a)
    pk = max(a, key=a.get)
    lens = json.loads(Path(f'results/mech/lens_{t}.json').read_text())['summary']
    dec = next(i for i, x in enumerate(lens['current']['frac_old']) if x < 0.4)
    rows.append(f"{name} & {L} & {a[pk]:.2f} & {pk} ({100*pk/L:.0f}\\%) & {dec} ({100*dec/L:.0f}\\%) & {a[L-1]:.2f} & "
                f"{100*(1-lens['historical']['frac_old'][-1]):.0f} / {100*(1-lens['current']['frac_old'][-1]):.0f} \\\\")
L = [r'\begin{table}[h]\centering\small', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{lrrrrrr}', r'\toprule',
     r'Model & Layers & Peak AUC & Peak layer & Answer layer & Final AUC & Newer preferred (hist./cur., \%) \\', r'\midrule'] + rows + [
     r'\bottomrule\end{tabular}',
     r'\caption{Decodability of the requested version at the answer position (AUC of the projection on the historical-minus-current direction, 544 TempoMed test pairs) and the first layer at which the logit lens shows a clear preference between the older and newer option (fewer than 40\% of current queries prefer the older option). Last column: share of pairs whose final-layer logit lens prefers the newer option.}',
     r'\label{tab:mech}\end{table}']
Path('neurips/generated/mech.tex').write_text('\n'.join(L) + '\n')
print('\n'.join(rows))
