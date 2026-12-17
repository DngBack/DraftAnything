"""Exploratory mechanism analyses behind paper/RESEARCH_DIRECTION.md. Run from bio-cl:
  PYTHONPATH=code python code/deep_analysis.py
Uses stored predictions plus the dating-probe outputs (probe_progress_prior.py). Writes
results/DEEP_ANALYSIS.md. All analyses are post hoc and exploratory.
"""
import json
import math
import re
from pathlib import Path

import numpy as np

from make_tables import MODELS, TEMPO, load_meta, load_results, predict
from paired_versions import matched
from splits import guideline_components

BINS = [(0, 2022), (2023, 2024), (2025, 2030)]
PROBES = [('options', 'results/progress_qwen3_4b.jsonl', 'Qwen3-4B'),
          ('options', 'results/progress_qwen3_8b_fp8.jsonl', 'Qwen3-8B (FP8)'),
          ('passages', 'results/progress_pass_qwen3_4b.jsonl', 'Qwen3-4B'),
          ('passages', 'results/progress_pass_qwen3_8b_fp8.jsonl', 'Qwen3-8B (FP8)')]


def lg(p):
    return math.log(max(p, 1e-9))


def auc(score, label):
    s, y = np.array(score), np.array(label, bool)
    pos, neg = s[y], s[~y]
    return float(np.mean(pos[:, None] > neg[None, :]) + .5 * np.mean(pos[:, None] == neg[None, :]))


def probe_scores(path):
    by = {}
    for r in map(json.loads, open(path)):
        by.setdefault(r['idx'], {})[r['order']] = r
    return {i: ((v['new-first']['p_new'] + v['old-first']['p_new']) / 2, v['new-first']['year_current'])
            for i, v in by.items() if len(v) == 2}


def main():
    meta = load_meta(TEMPO)
    groups = guideline_components(list(meta.values()))
    pairs = matched(meta, groups)
    sup = {r['idx']: r for r in map(json.loads, open('results/support_qwen3_32b.jsonl'))}
    answerable = [i for i in pairs if min(sup[i]['cur_supported'], sup[i]['prior_supported']) >= .5]
    audit = json.loads(Path('results/evaluation_audit_component.json').read_text())
    choice = {r['model']: r for r in audit['comparisons'] if r['dataset'] == 'TempoMed' and r['baseline'] == 'cad'}
    data = {name: load_results(path, meta) for path, name in MODELS}
    out = ['# Deep analysis (exploratory, post hoc)', '', f'Component test split, {len(pairs)} matched pairs '
           f'({len(answerable)} judge-supported).', '']

    out += ['## 1. Where RCD still fails', '',
            '| Model | RCD paired | Only current wrong | Only historical wrong | Both wrong | Wrong historical picks newer | Route historical picks newer | Oracle(route, RCD) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, d in data.items():
        c, keep = choice[name], set(pairs).__contains__
        r = predict(d, meta, c['positive'], c['alpha'], None, keep)
        ro = predict(d, meta, 'route', 0, None, keep)
        cw = np.array([not r[i, 'current'][0] for i in pairs])
        hw = np.array([not r[i, 'historical'][0] for i in pairs])
        wrong_new = np.mean([r[i, 'historical'][1] == 'cur' for i in pairs if not r[i, 'historical'][0]])
        orc = np.mean([(r[i, 'current'][0] or ro[i, 'current'][0]) and (r[i, 'historical'][0] or ro[i, 'historical'][0]) for i in pairs])
        out.append(f'| {name} | {100*np.mean(~cw & ~hw):.1f} | {100*np.mean(cw & ~hw):.1f} | {100*np.mean(~cw & hw):.1f} | '
                   f'{100*np.mean(cw & hw):.1f} | {100*wrong_new:.0f} | {100*np.mean([ro[i, "historical"][1] == "cur" for i in pairs]):.1f} | {100*orc:.1f} |')

    out += ['', '## 2. Natural experiment: guideline year relative to model training', '',
            'Closed-book and options-only preference for the newer recommendation (current query), by year of the newer guideline. '
            'Most 2025 guidelines postdate the training data of these models.', '',
            '| Model | ' + ' | '.join(f'{a}-{b}: closed / options-only (n)' for a, b in BINS) + ' |', '|---|---:|---:|---:|']
    for name, d in data.items():
        cells = []
        for a, b in BINS:
            ids = [i for i in pairs if a <= meta[i, 'current']['year_current'] <= b]
            cb = np.mean([d[i, 'current', 'closed']['p_cur'] > d[i, 'current', 'closed']['p_prior'] for i in ids])
            oo = np.mean([d[i, 'current', 'options_only']['p_cur'] > d[i, 'current', 'options_only']['p_prior'] for i in ids])
            cells.append(f'{100*cb:.0f} / {100*oo:.0f} ({len(ids)})')
        out.append(f'| {name} | ' + ' | '.join(cells) + ' |')

    out += ['', '## 3. Dating probe: which of two texts is from the newer version?', '',
            'No vignette, no evidence, no years. Order-debiased (average over both orders). Options are GPT-written benchmark '
            'options; passages are authentic guideline excerpts with four-digit years masked.', '',
            '| Text | Model | All | ' + ' | '.join(f'{a}-{b}' for a, b in BINS) + ' |', '|---|---|---:|---:|---:|---:|']
    probes = {}
    for src, path, name in PROBES:
        if not Path(path).exists():
            continue
        s = probe_scores(path)
        probes[src, name] = s
        cells = [f'{100*np.mean([p > .5 for p, y in s.values() if a <= y <= b]):.1f}' for a, b in BINS]
        out.append(f'| {src} | {name} | {100*np.mean([p > .5 for p, _ in s.values()]):.1f} | ' + ' | '.join(cells) + ' |')

    out += ['', '## 4. What predicts a historical answer that follows the newer recommendation?', '',
            'AUC over component-test pairs. Outcome: newer recommendation chosen for the historical query.', '',
            '| Model | Evidence | Rate | Dating probe (options) | Closed-book margin | Options-only margin |', '|---|---|---:|---:|---:|---:|']
    for (src, pname), s in probes.items():
        if src != 'options':
            continue
        name = pname.replace(' (FP8)', '')
        d = data[name]
        for cond in ('prior', 'both'):
            err = [d[i, 'historical', cond]['pred_role'] == 'cur' for i in pairs]
            out.append(f'| {name} | {cond} | {100*np.mean(err):.1f} | {auc([s[i][0] for i in pairs], err):.2f} | '
                       f'{auc([lg(d[i, "current", "closed"]["p_cur"]) - lg(d[i, "current", "closed"]["p_prior"]) for i in pairs], err):.2f} | '
                       f'{auc([lg(d[i, "current", "options_only"]["p_cur"]) - lg(d[i, "current", "options_only"]["p_prior"]) for i in pairs], err):.2f} |')

    out += ['', '## 5. Directional asymmetry of evidence following', '',
            'Single-version evidence that conflicts with the closed-book belief. Update: current query, current evidence, belief '
            'favours the prior option. Regress: historical query, prior evidence, belief favours the current option. '
            'Matched: weighted over quartiles of the closed-book margin. Confounded by vignettes written for the newer answer.', '',
            '| Model | Update follows (all) | Regress follows (all) | Gap all | Gap answerable | Gap margin-matched |', '|---|---:|---:|---:|---:|---:|']
    for name, d in data.items():
        m = {i: lg(d[i, 'current', 'closed']['p_cur']) - lg(d[i, 'current', 'closed']['p_prior']) for i in pairs}
        fu = lambda ids: [d[i, 'current', 'current']['pred_role'] == 'cur' for i in ids if m[i] < 0]
        fr = lambda ids: [d[i, 'historical', 'prior']['pred_role'] == 'prior' for i in ids if m[i] > 0]
        gap = lambda ids: 100 * (np.mean(fu(ids)) - np.mean(fr(ids)))
        edges = np.quantile(np.abs(list(m.values())), [0, .25, .5, .75, 1.0])
        edges[-1] += 1e-9
        gw = w = 0
        for k in range(4):
            ids = [i for i in pairs if edges[k] <= abs(m[i]) < edges[k + 1]]
            u, r = fu(ids), fr(ids)
            if u and r:
                gw += min(len(u), len(r)) * (np.mean(u) - np.mean(r))
                w += min(len(u), len(r))
        out.append(f'| {name} | {100*np.mean(fu(pairs)):.0f} | {100*np.mean(fr(pairs)):.0f} | {gap(pairs):+.0f} | '
                   f'{gap(answerable):+.0f} | {100*gw/w:+.0f} |')

    out += ['', '## 6. Does the RCD gain grow with overlap between versions?', '',
            'Jaccard overlap of word sets (4+ letters) between the two versions\' excerpts, tertiles. Paired-accuracy gain of RCD over CAD.', '',
            '| Model | Low | Mid | High |', '|---|---:|---:|---:|']
    tok = lambda ps: set(re.findall(r'[a-z]{4,}', ' '.join(p['text'] for p in ps).lower()))
    ov = {i: len(tok(meta[i, 'current']['evidence']['current']) & tok(meta[i, 'current']['evidence']['prior'])) /
          max(1, len(tok(meta[i, 'current']['evidence']['current']) | tok(meta[i, 'current']['evidence']['prior']))) for i in pairs}
    q = np.quantile(list(ov.values()), [1 / 3, 2 / 3])
    tert = lambda i: 0 if ov[i] <= q[0] else 1 if ov[i] <= q[1] else 2
    for name, d in data.items():
        c, keep = choice[name], set(pairs).__contains__
        r = predict(d, meta, c['positive'], c['alpha'], None, keep)
        k = predict(d, meta, 'cad', c['baseline_alpha'], None, keep)
        pj = lambda o, ids: np.mean([o[i, 'current'][0] and o[i, 'historical'][0] for i in ids])
        cells = [f'{100*(pj(r, ids) - pj(k, ids)):+.1f}' for ids in ([i for i in pairs if tert(i) == t] for t in range(3))]
        out.append(f'| {name} | ' + ' | '.join(cells) + ' |')

    Path('results/DEEP_ANALYSIS.md').write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
