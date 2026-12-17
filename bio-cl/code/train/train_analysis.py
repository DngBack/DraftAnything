"""Effect of counterfactual source-swap tuning. Run from bio-cl:
  PYTHONPATH=code python code/train/train_analysis.py
Compares base Qwen3-8B, the no-swap control and the source-swap adapter on
(1) TempoMed component-test pairs (training used component-dev items only),
(2) the date-swap diagnostic (version_controls, component-test, judge-supported),
(3) the symmetric as-of testbed: medicine items from test components only, software (unseen domain).
"""
import json
from pathlib import Path

import numpy as np

from make_tables import TEMPO, load_meta
from paired_versions import cluster_ci, matched
from splits import guideline_components, split_of

R = 'results/train'


def tempo(path, meta, pairs):
    d = {(r['idx'], r['variant'], r['condition']): r for r in map(json.loads, open(path))}
    get = lambda i, v, c: d[i, v, c]
    out = {}
    for c in ('both', 'prior', 'current', 'closed', 'options_only'):
        if (pairs[0], 'current', c) not in d:
            continue
        if c in ('both',):
            out['paired'] = np.array([get(i, 'current', c)['correct'] and get(i, 'historical', c)['correct'] for i in pairs])
            out['newnew'] = float(np.mean([get(i, 'current', c)['pred_role'] == 'cur' and get(i, 'historical', c)['pred_role'] == 'cur' for i in pairs]))
        if c in ('prior', 'current'):
            v = 'historical' if c == 'prior' else 'current'
            out[f'route_{v}'] = float(np.mean([get(i, v, c)['correct'] for i in pairs]))
        if c in ('closed', 'options_only'):
            out[f'{c}_current_acc'] = float(np.mean([get(i, 'current', c)['correct'] for i in pairs]))
    return out


def vc(path):
    meta = {(r['idx'], r['variant']): r for r in map(json.loads, open('data/processed/version_controls.jsonl'))}
    cell = {}
    for r in map(json.loads, open(path)):
        m = meta[r['idx'], r['variant']]
        cell.setdefault((m['variant'], m['year_mapping']), []).append(r['correct'])
    return {f'{v}|{mp}': float(np.mean(x)) for (v, mp), x in cell.items()}


def asof(path, test_med):
    meta = {(r['idx'], r['variant']): r for r in map(json.loads, open('data/asof/asof_eval_v1.jsonl'))}
    d = {(r['idx'], r['variant'], r['condition']): r for r in map(json.loads, open(path))}
    out = {}
    for dom in ('medicine', 'software'):
        items = sorted({m['item'] for m in meta.values() if m['domain'] == dom and (dom != 'medicine' or m['uid'] in test_med)})
        for mp in ('original', 'swapped'):
            k = lambda it, v, c: d[(it * 2 + (mp == 'swapped'), v, c)]
            ok = [it for it in items if all((it * 2 + (mp == 'swapped'), v, 'both') in d for v in ('current', 'historical'))]
            out[f'{dom}|{mp}|paired'] = float(np.mean([k(it, 'current', 'both')['correct'] and k(it, 'historical', 'both')['correct'] for it in ok]))
            out[f'{dom}|{mp}|hist'] = float(np.mean([k(it, 'historical', 'both')['correct'] for it in ok]))
            out[f'{dom}|{mp}|cur'] = float(np.mean([k(it, 'current', 'both')['correct'] for it in ok]))
        out[f'{dom}|n'] = len(items)
    return out


def main():
    meta = load_meta(TEMPO)
    groups = guideline_components(list(meta.values()))
    pairs = matched(meta, groups)
    test_med = {f'med:{i}' for (i, v) in meta if v == 'current' and split_of(groups[i]) == 'test'}
    T = lambda tag: dict(tempo=f'{R}/tempo_{tag}.jsonl', vc=f'{R}/vc_{tag}.jsonl', asof=f'{R}/asof_{tag}.jsonl')
    rows = {'base': dict(tempo='results/qwen3_8b_v2.jsonl', vc='results/diag/vc_qwen3_8b.jsonl', asof=f'{R}/asof_qwen3_8b_base.jsonl'),
            'no-swap': T('qwen3_8b_noswap'), 'source-swap': T('qwen3_8b_swap'),
            'no-swap s1': T('qwen3_8b_noswap_s1'), 'source-swap s1': T('qwen3_8b_swap_s1'),
            'llama base': T('llama31_8b_base'), 'llama no-swap': T('llama31_8b_noswap'), 'llama source-swap': T('llama31_8b_swap'),
            'llama no-swap s1': T('llama31_8b_noswap_s1'), 'llama source-swap s1': T('llama31_8b_swap_s1'),
            'qwen3_14b base': T('qwen3_14b_base'), 'qwen3_14b no-swap': T('qwen3_14b_noswap'), 'qwen3_14b source-swap': T('qwen3_14b_swap')}
    res, lines = {}, ['# Source-swap tuning (Qwen3-8B, LoRA; trained on TempoMed component-dev only)', '']
    for name, f in rows.items():
        r = {}
        if Path(f['tempo']).exists():
            r['tempo'] = tempo(f['tempo'], meta, pairs)
        if Path(f['vc']).exists():
            r['vc'] = vc(f['vc'])
        if Path(f['asof']).exists():
            r['asof'] = asof(f['asof'], test_med)
        res[name] = r
    base_pj = res['base']['tempo']['paired']
    base_of = lambda name: res['llama base']['tempo']['paired'] if name.startswith('llama') else (res['qwen3_14b base']['tempo']['paired'] if name.startswith('qwen3_14b') else base_pj)
    lines += ['| Model | TempoMed paired | New/New | Hist. (old version only) | Closed-book current | Options-only current | Date-swap diag. hist acc (orig / swapped) | AsOf-Med paired (orig / swapped) | AsOf-Code paired (orig / swapped) |',
              '|---|---|---:|---:|---:|---:|---|---|---|']
    for name, r in res.items():
        t, v, a = r.get('tempo', {}), r.get('vc', {}), r.get('asof', {})
        cell = '–'
        if 'paired' in t:
            dl = t['paired'].astype(int) - base_of(name).astype(int)
            lo, hi = cluster_ci(dl, [groups[i] for i in pairs])
            cell = f"{100*t['paired'].mean():.1f}" + ('' if 'base' in name else f" ({100*dl.mean():+.1f} [{100*lo:+.1f}, {100*hi:+.1f}])")
        g = lambda dct, k: f"{100*dct[k]:.1f}" if k in dct else '–'
        lines.append(f"| {name} | {cell} | {g(t, 'newnew')} | {g(t, 'route_historical')} | {g(t, 'closed_current_acc')} | {g(t, 'options_only_current_acc')} | "
                     f"{g(v, 'historical|original')} / {g(v, 'historical|swapped')} | {g(a, 'medicine|original|paired')} / {g(a, 'medicine|swapped|paired')} | "
                     f"{g(a, 'software|original|paired')} / {g(a, 'software|swapped|paired')} |")
    for name in res:
        if 'tempo' in res[name]:
            res[name]['tempo']['paired'] = float(res[name]['tempo']['paired'].mean())
    Path('results/TRAIN_ANALYSIS.md').write_text('\n'.join(lines) + '\n')
    Path('results/train_analysis.json').write_text(json.dumps(res, indent=1))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()


def latex(models=(('base', 'Qwen3-8B'), ('no-swap', '+ tuning, no swaps'), ('source-swap', '+ tuning, source swaps'),
                  ('no-swap s1', '+ no swaps (seed 1)'), ('source-swap s1', '+ source swaps (seed 1)'),
                  ('llama base', 'Llama-3.1-8B'), ('llama no-swap', '+ tuning, no swaps'), ('llama source-swap', '+ tuning, source swaps'),
                  ('llama no-swap s1', '+ no swaps (seed 1)'), ('llama source-swap s1', '+ source swaps (seed 1)'),
                  ('qwen3_14b base', 'Qwen3-14B'), ('qwen3_14b no-swap', '+ tuning, no swaps'), ('qwen3_14b source-swap', '+ tuning, source swaps'))):
    r = json.loads(Path('results/train_analysis.json').read_text())
    f = lambda d, k: f"{100*d[k]:.1f}" if k in d else '--'
    L = [r'\begin{table}[t]\centering\small', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{lrrrrrrr}', r'\toprule',
         r' & \multicolumn{3}{c}{TempoMed (test)} & \multicolumn{2}{c}{AsOf-Med} & \multicolumn{2}{c}{AsOf-Code} \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
         r'Model & Paired & Hist.\ orig./swap & Closed-book & orig. & swap & orig. & swap \\', r'\midrule']
    for k, name in models:
        if k not in r:
            continue
        t, v, a = r[k].get('tempo', {}), r[k].get('vc', {}), r[k].get('asof', {})
        L.append(f"{name} & {f(t, 'paired')} & {f(v, 'historical|original')} / {f(v, 'historical|swapped')} & {f(t, 'closed_current_acc')} & "
                 f"{f(a, 'medicine|original|paired')} & {f(a, 'medicine|swapped|paired')} & {f(a, 'software|original|paired')} & {f(a, 'software|swapped|paired')}" + r' \\')
    L += [r'\bottomrule\end{tabular}\end{adjustbox}',
          r'\caption{Fine-tuning Qwen3-8B (LoRA) on 1{,}890 examples built from 159 TempoMed development items, with and without counterfactual date swaps (same number of steps). Paired: both queries correct with both versions shown. Hist.\ orig./swap: historical accuracy on the date-swap diagnostic with original and swapped dates. Closed-book: current-query accuracy without evidence. AsOf-Med (new scenarios, test lineages only) and AsOf-Code (unseen domain): paired accuracy with original and with swapped dates.}',
          r'\label{tab:train}\end{table}']
    Path('neurips/generated/train.tex').write_text('\n'.join(L) + '\n')


if __name__ == '__main__' and len(__import__('sys').argv) > 1 and __import__('sys').argv[1] == 'latex':
    latex()
