"""LaTeX tables for the symmetric testbed from results/ASOF_*.json. Run from bio-cl:
  python code/asof/asof_tables.py results/ASOF_V1.json [results/ASOF_LAW.json]
"""
import json
import sys
from pathlib import Path

NAMES = {'qwen3_4b': 'Qwen3-4B', 'qwen3_8b': 'Qwen3-8B', 'qwen3_14b': 'Qwen3-14B', 'qwen3_32b': 'Qwen3-32B',
         'qwen25_72b': 'Qwen2.5-72B', 'olmo2_7b': 'OLMo-2-7B', 'olmo2_13b': 'OLMo-2-13B', 'olmo2_32b': 'OLMo-2-32B',
         'mistral24b': 'Mistral-24B', 'phi4': 'Phi-4', 'llama31_8b': 'Llama-3.1-8B', 'llama33_70b': 'Llama-3.3-70B',
         'gemma3_12b': 'Gemma-3-12B', 'granite33_8b': 'Granite-3.3-8B'}
DOMS = [('medicine', 'Medicine'), ('software', 'Software'), ('law', 'Law')]


def main(paths):
    res = {}
    for p in paths:
        for m, r in json.loads(Path(p).read_text()).items():
            res.setdefault(m, {}).update(r)
    doms = [(d, t) for d, t in DOMS if any(d in r for r in res.values())]
    models = [m for m in NAMES if m in res]
    L = [r'\begin{table*}[t]\centering\small', r'\setlength{\tabcolsep}{2.5pt}',
         r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{l' + 'rrrr' * len(doms) + '}', r'\toprule',
         ' & ' + ' & '.join(r'\multicolumn{4}{c}{' + f'{t} ($n={max(res[m][d]["n"] for m in models if d in res[m])}$)' + '}' for d, t in doms) + r' \\',
         ''.join(rf'\cmidrule(lr){{{2 + 4*k}-{5 + 4*k}}}' for k in range(len(doms))),
         'Model & ' + ' & '.join(['New/New', 'Old/Old', r'Hist.\ newer: orig.$\to$swap', 'Asym.'] * len(doms)) + r' \\', r'\midrule']
    for m in models:
        cells = []
        for d, _ in doms:
            o = res[m].get(d)
            if not o:
                cells += ['--'] * 4
                continue
            cells += [f"{100*o['both_newnew']:.0f}", f"{100*o['both_oldold']:.0f}",
                      f"{100*o['hist_newer_original']:.0f}$\\to${100*o['hist_newer_swapped']:.0f}", f"{100*o['asym_matched']:+.0f}"]
        L.append(NAMES[m] + ' & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule\end{tabular}\end{adjustbox}',
          r'\caption{Symmetric testbed. New/New and Old/Old: share of pairs (\%) for which the newer or older answer is chosen '
          r'for both dates with both versions shown. Hist.\ newer: share of historical queries answered with the newer content, with '
          r'original and with swapped dates (in the swapped condition the requested date is the later one, but it labels the older '
          r'text). Asym.: evidence-following gap (points) between newer-than-belief and older-than-belief evidence, matched on the '
          r'strength of the closed-book belief.}', r'\label{tab:asof}\end{table*}']
    Path('neurips/generated').mkdir(exist_ok=True)
    Path('neurips/generated/asof_main.tex').write_text('\n'.join(L) + '\n')
    # method table
    M = [r'\begin{table}[t]\centering\small', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{l' + 'rrr' * len(doms) + '}', r'\toprule',
         ' & ' + ' & '.join(r'\multicolumn{3}{c}{' + t + '}' for _, t in doms) + r' \\',
         ''.join(rf'\cmidrule(lr){{{2 + 3*k}-{4 + 3*k}}}' for k in range(len(doms))),
         'Model & ' + ' & '.join(['CAD', 'Unrel.', r'\textsc{RCD}'] * len(doms)) + r' \\', r'\midrule']
    for m in models:
        cells = []
        for d, _ in doms:
            o = res[m].get(d)
            cells += ['--'] * 3 if not o else [f"{100*o['cad_paired']:.1f}", f"{100*o['rcd_unrel_paired']:.1f}", f"{100*o['rcd_paired']:.1f}"]
        M.append(NAMES[m] + ' & ' + ' & '.join(cells) + r' \\')
    M += [r'\bottomrule\end{tabular}\end{adjustbox}',
          r'\caption{Paired accuracy (\%) on held-out groups of the symmetric testbed: context-aware decoding, the version contrast with '
          r'unrelated text as negative, and \textsc{RCD}. Contrast weights are selected on development groups.}', r'\label{tab:asof_rcd}\end{table}']
    Path('neurips/generated/asof_rcd.tex').write_text('\n'.join(M) + '\n')
    print('tables written for', len(models), 'models,', [d for d, _ in doms])


if __name__ == '__main__':
    main(sys.argv[1:])
