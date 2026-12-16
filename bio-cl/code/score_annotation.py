"""Score human annotations against the LLM judges.

Reads one or more filled copies of annotation/annotation_sheet.xlsx (one per annotator) and reports:
  Task A: agreement and Cohen's kappa of each annotator with the Qwen3-32B judge (and Mistral judge where
          available), inter-annotator kappa, and per-method accuracy under human vs judge labels.
  Task B: agreement and kappa of each annotator with the support judge.

Usage: python score_annotation.py annotator1.xlsx [annotator2.xlsx ...]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan"), float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def read(path):
    wb = load_workbook(path, read_only=True)
    a = {}
    for row in wb["A_freeform"].iter_rows(min_row=2, values_only=True):
        if row[0] and row[5] not in (None, ""):
            a[row[0]] = str(row[5]).strip().rstrip(".0")
    b = {}
    for row in wb["B_support"].iter_rows(min_row=2, values_only=True):
        if row[0] and row[3] not in (None, ""):
            b[row[0]] = str(row[3]).strip().capitalize()
    return a, b


def main(paths):
    key_a = {k["id"]: k for k in map(json.loads, open(ROOT / "annotation/key_A.jsonl"))}
    key_b = {k["id"]: k for k in map(json.loads, open(ROOT / "annotation/key_B.jsonl"))}
    humans = []
    for p in paths:
        a, b = read(p)
        bad = [v for v in a.values() if v not in ("1", "2", "3")] + [v for v in b.values() if v not in ("Yes", "No")]
        if bad:
            print(f"{p}: {len(bad)} invalid labels ignored, e.g. {bad[:3]}")
        lab_a = {i: (key_a[i]["ref1"] if v == "1" else key_a[i]["ref2"] if v == "2" else "NEITHER")
                 for i, v in a.items() if v in ("1", "2", "3")}
        lab_b = {i: v for i, v in b.items() if v in ("Yes", "No")}
        humans.append((Path(p).stem, lab_a, lab_b))

    for name, la, lb in humans:
        print(f"\n== {name}: task A n={len(la)}, task B n={len(lb)}")
        ids = sorted(la)
        po, k = kappa([la[i] for i in ids], [key_a[i]["judge_qwen"] for i in ids])
        print(f"  A vs Qwen3-32B judge: agreement {po:.3f} kappa {k:.3f}")
        ids_m = [i for i in ids if key_a[i]["judge_mistral"]]
        po, k = kappa([la[i] for i in ids_m], [key_a[i]["judge_mistral"] for i in ids_m])
        print(f"  A vs Mistral judge (n={len(ids_m)}): agreement {po:.3f} kappa {k:.3f}")
        acc = defaultdict(lambda: [0, 0, 0])
        for i in ids:
            g = "CURRENT" if key_a[i]["variant"] == "current" else "PRIOR"
            c = acc[key_a[i]["method"]]
            c[0] += la[i] == g
            c[1] += key_a[i]["judge_qwen"] == g
            c[2] += 1
        print("  accuracy on sample, human vs judge: " +
              ", ".join(f"{m} {100 * h / n:.0f}/{100 * j / n:.0f}" for m, (h, j, n) in sorted(acc.items())))
        ids = sorted(lb)
        po, k = kappa([lb[i] for i in ids], [key_b[i]["judge"] for i in ids])
        print(f"  B vs support judge: agreement {po:.3f} kappa {k:.3f}")

    for x in range(len(humans)):
        for y in range(x + 1, len(humans)):
            (n1, a1, b1), (n2, a2, b2) = humans[x], humans[y]
            ia, ib = sorted(a1.keys() & a2.keys()), sorted(b1.keys() & b2.keys())
            print(f"\n{n1} vs {n2}: A kappa {kappa([a1[i] for i in ia], [a2[i] for i in ia])[1]:.3f} (n={len(ia)}), "
                  f"B kappa {kappa([b1[i] for i in ib], [b2[i] for i in ib])[1]:.3f} (n={len(ib)})")


if __name__ == "__main__":
    main(sys.argv[1:])
