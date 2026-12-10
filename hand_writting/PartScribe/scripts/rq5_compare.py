"""RQ5: paired writer-bootstrap comparison of downstream OCR runs (plan 261126_01 §5.6/§5.7).

Each run dir holds final.json with per_writer_heldout {writer: [ok, n]} (train_downstream_ocr.py, v1 eval).
Runs of one arm (several OCR seeds) are pooled per writer; the CI resamples writers (same writers for A and B).

    python scripts/rq5_compare.py --a 'runs/rq5/glyph_s*' --b 'runs/rq5/nfd_s*'
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np


def pool(pattern):
    runs = [json.loads((Path(d) / 'final.json').read_text()) for d in sorted(glob.glob(pattern))
            if (Path(d) / 'final.json').exists()]
    runs = [r for r in runs if 'per_writer_heldout' in r]
    acc = {}
    for r in runs:
        for w, (ok, n) in r['per_writer_heldout'].items():
            v = acc.setdefault(w, [0, 0])
            v[0] += ok
            v[1] += n
    return acc, runs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--n-boot', type=int, default=2000)
    a = ap.parse_args()
    (pa, ra), (pb, rb) = pool(a.a), pool(a.b)
    ws = sorted(set(pa) & set(pb))
    A, B = np.array([pa[w] for w in ws], float), np.array([pb[w] for w in ws], float)
    diff = B[:, 0].sum() / B[:, 1].sum() - A[:, 0].sum() / A[:, 1].sum()
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(a.n_boot):
        i = rng.integers(len(ws), size=len(ws))
        boots.append(B[i, 0].sum() / B[i, 1].sum() - A[i, 0].sum() / A[i, 1].sum())
    seed_acc = lambda rs: [round(r['heldout_char_acc'], 3) for r in rs]
    out = {'A': a.a, 'B': a.b, 'acc_A': A[:, 0].sum() / A[:, 1].sum(), 'acc_B': B[:, 0].sum() / B[:, 1].sum(),
           'diff_B_minus_A': diff, 'ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
           'n_writers': len(ws), 'seeds_A': seed_acc(ra), 'seeds_B': seed_acc(rb),
           'control_cer_A': float(np.mean([r['control_cer'] for r in ra])),
           'control_cer_B': float(np.mean([r['control_cer'] for r in rb]))}
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
