"""Recency override within strata of the options-only artifact and the year-substitution scan.
Run from bio-cl; uses stored predictions only. Writes results/OVERRIDE_STRATA.md."""
import json
import re
from pathlib import Path

import numpy as np

from make_tables import MODELS, TEMPO, load_meta, load_results
from paired_versions import matched
from splits import guideline_components


def anchor_flag(q, year):
    other = set(re.findall(r'(?<!\d)(?:19|20)\d\d(?!\d)', q)) - {str(year)}
    return bool(other or re.search(r'compared (with|to) the|EWGSOP2', q, re.I))


def main():
    meta = load_meta(TEMPO)
    groups = guideline_components(list(meta.values()))
    pairs = matched(meta, groups)
    flagged = {i for i in pairs if anchor_flag(meta[i, 'historical']['question'], meta[i, 'historical']['year_prior'])}
    lines = ['# Recency override by stratum', '',
             f'{len(pairs)} component-test pairs, both versions shown. New/New: newer recommendation chosen for both queries. '
             'Options-only strata use the prediction without vignette or evidence. '
             f'Anchor scan flags {len(flagged)} historical questions that mention another year or a versioned guideline name.', '',
             '| Model | New/New all | Options-only picks newer: n, New/New | Options-only picks other: n, New/New, Old/Old | Excluding anchor flags: n, New/New |',
             '|---|---:|---:|---:|---:|']
    for path, name in MODELS:
        d = load_results(path, meta)
        nn = {i: all(d[i, v, 'both']['pred_role'] == 'cur' for v in ('current', 'historical')) for i in pairs}
        oo = {i: d[i, 'current', 'options_only']['pred_role'] == 'cur' for i in pairs}
        a = [i for i in pairs if oo[i]]
        b = [i for i in pairs if not oo[i]]
        c = [i for i in pairs if i not in flagged]
        old = {i: all(d[i, v, 'both']['pred_role'] == 'prior' for v in ('current', 'historical')) for i in pairs}
        f = lambda s: f'{len(s)}, {100*np.mean([nn[i] for i in s]):.1f}'
        lines.append(f'| {name} | {100*np.mean(list(nn.values())):.1f} | {f(a)} | {f(b)}, {100*np.mean([old[i] for i in b]):.1f} | {f(c)} |')
    Path('results/OVERRIDE_STRATA.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
