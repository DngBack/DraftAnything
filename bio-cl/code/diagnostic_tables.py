"""LaTeX tables for the diagnostics, generated from result JSONs. Run from bio-cl after
version_controls.py, negative_controls.py and adacad.py."""
import json
from pathlib import Path

OUT = Path('paper/generated')
SHORT = {'Qwen/Qwen3-4B': 'Qwen3-4B', 'Qwen/Qwen3-8B': 'Qwen3-8B$^\\dagger$',
         'allenai/OLMo-2-1124-7B-Instruct': 'OLMo-2-7B$^\\dagger$'}


def version_controls():
    s = json.loads(Path('results/version_controls.json').read_text())
    models = [m for m in SHORT if m in s]
    head = ' & '.join(r'\multicolumn{2}{c}{' + SHORT[m] + '}' for m in models)
    rule = ''.join(rf'\cmidrule(lr){{{3 + 2*k}-{4 + 2*k}}}' for k in range(len(models)))
    lines = [r'\begin{table}[t]\centering\small', r'\setlength{\tabcolsep}{3pt}',
             r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{ll' + 'rr' * len(models) + '}', r'\toprule',
             r' & & ' + head + r' \\', rule,
             r'Year labels & Newer text & ' + ' & '.join(['Cur.', 'Hist.'] * len(models)) + r' \\', r'\midrule']
    for mp, o in (('original', 'prior-first'), ('original', 'current-first'),
                  ('swapped', 'prior-first'), ('swapped', 'current-first')):
        cells = []
        for m in models:
            cells += [f"{100*s[m][f'current|{mp}|{o}']['newer']:.0f}", f"{100*s[m][f'historical|{mp}|{o}']['newer']:.0f}"]
        lines.append(f"{mp.capitalize()} & {'last' if o == 'prior-first' else 'first'} & " + ' & '.join(cells) + r' \\')
    n = s[models[0]]['historical|original|prior-first']['n']
    lines += [r'\bottomrule\end{tabular}\end{adjustbox}',
              r'\caption{Percentage of answers selecting the \emph{content} of the newer recommendation, on ' + str(n) +
              " judge-supported test pairs with both versions shown. Swapped labels give each version the other's "
              r'publication year and change the requested year accordingly, so the correct content is unchanged; a model '
              r'that followed dates would choose the newer content for current (Cur.) and the older content for historical '
              r'(Hist.) questions in every row. $^\dagger$FP8 weights.}', r'\label{tab:controls}\end{table}']
    (OUT / 'version_controls.tex').write_text('\n'.join(lines) + '\n')


def negative_controls():
    s = json.loads(Path('results/negative_controls.json').read_text())
    lines = [r'\begin{table}[t]\centering\small', r'\setlength{\tabcolsep}{3pt}',
             r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{lrrrrl}', r'\toprule',
             r' & & & \multicolumn{2}{c}{RCD negative} & \\', r'\cmidrule(lr){4-5}',
             r'Model & Route & CAD & Unrelated & Other version & $\Delta$ [95\% CI] \\', r'\midrule']
    for name, r in s.items():
        lo, hi = (100 * x for x in r['rcd-rcd_unrel']['ci'])
        label = name.replace('-FP8', r'$^\dagger$')
        lines.append(f"{label} & {100*r['route']['paired']:.1f} & {100*r['cad']['paired']:.1f} & "
                     f"{100*r['rcd_unrel']['paired']:.1f} & {100*r['rcd']['paired']:.1f} & "
                     f"{100*r['rcd-rcd_unrel']['delta']:+.1f} [{lo:.1f}, {hi:.1f}]" + r' \\')
    lines += [r'\bottomrule\end{tabular}\end{adjustbox}',
              r'\caption{Paired accuracy (\%) on the component test split when the RCD negative is the other version of '
              "the same guideline or length- and year-matched excerpts from an unrelated guideline. Each method's "
              r'$\alpha$ is selected on development data. $\Delta$: other version minus unrelated, component bootstrap. '
              r'$^\dagger$FP8 weights, all conditions rescored.}', r'\label{tab:negctrl}\end{table}']
    (OUT / 'negative_controls.tex').write_text('\n'.join(lines) + '\n')


def adacad():
    s = json.loads(Path('results/adacad.json').read_text())
    lines = [r'\begin{table}[ht]\centering\small', r'\setlength{\tabcolsep}{3pt}',
             r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{lrrrrl}', r'\toprule',
             r'Model & Route & AdaCAD & Ada.\ RCD & RCD & RCD$-$AdaCAD \\', r'\midrule']
    for name, r in s.items():
        lo, hi = (100 * x for x in r['ci'])
        lines.append(f"{name} & {100*r['route']:.1f} & {100*r['adacad']:.1f} & {100*r['adarcd']:.1f} & {100*r['rcd']:.1f} & "
                     f"{100*r['delta']:+.1f} [{lo:.1f}, {hi:.1f}]" + r' \\')
    lines += [r'\bottomrule\end{tabular}\end{adjustbox}',
              r'\caption{Paired accuracy (\%) of the adaptive contrast of AdaCAD on the 544 component test pairs. '
              r'Ada.\ RCD applies the same adaptive weight with the other version as negative. RCD uses the settings of '
              r'Table~\ref{tab:pairs}. Intervals: component bootstrap, unadjusted.}', r'\label{tab:adacad}\end{table}']
    (OUT / 'adacad.tex').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    version_controls()
    negative_controls()
    adacad()
