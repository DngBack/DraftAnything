"""Phase 1.3 / RQ4: compare human annotation with the automatic labels (OCR ok, pair_ok).

Per arm (nfd / char / real): human accuracy (answer == 'dung') with a writer-bootstrap 95% CI, the
distribution of error types, and agreement of pair_ok and OCR-ok with the human label
(accuracy, Cohen's kappa, false-positive rate = automatic says correct, human says not).

    python scripts/analyze_annotation.py --kit runs/annot/kit_v1 --csv annotations.csv [--csv annotator2.csv]
With two CSV files, inter-annotator agreement (kappa) is reported too.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if len(a) == 0:
        return None
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else None


def read(path):
    with open(path, encoding='utf-8-sig') as f:
        return {(r['id'], r['position']): r['answer'] for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kit', type=Path, required=True)
    ap.add_argument('--csv', action='append', required=True)
    a = ap.parse_args()
    key = json.loads((a.kit / 'key.json').read_text())
    anns = [read(p) for p in a.csv]
    ann = anns[0]
    rows = defaultdict(list)    # arm -> (writer, human_ok, ocr_ok, pair_ok, answer)
    for (iid, pos), ans in ann.items():
        k = key[iid]
        auto = k['auto'][pos]
        rows[k['arm']].append((k['writer'], ans == 'dung', auto.get('ok'), auto.get('pair_ok'), ans))
    rng = np.random.default_rng(0)
    out = {'n_annotated': len(ann)}
    for arm, rs in sorted(rows.items()):
        by_w = defaultdict(list)
        for r in rs:
            by_w[r[0]].append(r[1])
        ws = list(by_w)
        boots = []
        for _ in range(1000):
            pick = [by_w[ws[i]] for i in rng.integers(len(ws), size=len(ws))]
            flat = [x for p in pick for x in p]
            boots.append(np.mean(flat))
        h = [r[1] for r in rs]
        res = {'n': len(rs), 'n_writers': len(ws), 'human_acc': float(np.mean(h)),
               'human_acc_ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
               'answers': dict(Counter(r[4] for r in rs))}
        for name, col in (('ocr_ok', 2), ('pair_ok', 3)):
            pairs = [(r[1], bool(r[col])) for r in rs if r[col] is not None]
            if not pairs:
                continue
            hu, au = zip(*pairs)
            hu, au = np.array(hu), np.array(au)
            res[name] = {'auto_acc': float(au.mean()), 'agreement': float((hu == au).mean()), 'kappa': kappa(hu, au),
                         'false_positive_rate': float((au & ~hu).sum() / max(au.sum(), 1)),
                         'false_negative_rate': float((~au & hu).sum() / max((~au).sum(), 1))}
        out[arm] = res
    if len(anns) > 1:
        common = sorted(set(anns[0]) & set(anns[1]))
        out['inter_annotator'] = {'n': len(common),
                                  'kappa_correct': kappa([anns[0][c] == 'dung' for c in common], [anns[1][c] == 'dung' for c in common]),
                                  'exact_agreement': float(np.mean([anns[0][c] == anns[1][c] for c in common]))}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (a.kit / 'analysis.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
