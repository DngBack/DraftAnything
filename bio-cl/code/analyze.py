"""Summarise evidence-condition results.

Usage: python analyze.py results1.jsonl [results2.jsonl ...]
"""
import json
import math
import random
import sys
from collections import defaultdict

ORDER = ["options_only", "closed", "prior", "current", "both", "rag", "rag_latest"]


def boot_ci(xs, n=2000, seed=0):
    rng = random.Random(seed)
    m = len(xs)
    if m == 0:
        return (float("nan"),) * 3
    means = sorted(sum(xs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return sum(xs) / m, means[int(0.025 * n)], means[int(0.975 * n)]


def fmt(t):
    return f"{100*t[0]:5.1f} [{100*t[1]:4.1f},{100*t[2]:4.1f}]"


def logistic_auc(x, y):
    """AUC of score x for binary label y (Mann-Whitney)."""
    pos = [a for a, b in zip(x, y) if b]
    neg = [a for a, b in zip(x, y) if not b]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


INVALID_HIST = set()
try:
    for _l in open("data/processed/tempomed_conditions.jsonl"):
        _r = json.loads(_l)
        if _r["variant"] == "historical" and not _r.get("hist_valid", True):
            INVALID_HIST.add(_r["idx"])
except FileNotFoundError:
    pass


def load_rows(paths):
    return [r for r in (json.loads(l) for p in paths for l in open(p))
            if not (r["variant"] == "historical" and r["idx"] in INVALID_HIST)]


def main(paths):
    rows = load_rows(paths)
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["prompt"], r["variant"], r["condition"])].append(r)

    for model, prompt in sorted({(r["model"], r["prompt"]) for r in rows}):
        print(f"\n=== {model} | prompt={prompt}")
        print(f"{'variant':10s} {'condition':11s} {'acc':>19s} {'picks-prior':>19s} {'picks-current':>19s} {'idk':>6s}  n")
        for v in ("current", "historical"):
            for c in ORDER:
                rs = by.get((model, prompt, v, c))
                if not rs:
                    continue
                acc = boot_ci([float(r["correct"]) for r in rs])
                pp = boot_ci([float(r["pred_role"] == "prior") for r in rs])
                pc = boot_ci([float(r["pred_role"] == "cur") for r in rs])
                idk = sum(r["pred_role"] == "idk" for r in rs) / len(rs)
                print(f"{v:10s} {c:11s} {fmt(acc)} {fmt(pp)} {fmt(pc)} {100*idk:5.1f}  {len(rs)}")

        # Mechanism: does closed-book belief in the prior option predict persistence under oracle evidence?
        closed = {r["idx"]: r for r in by.get((model, prompt, "current", "closed"), [])}
        for cond in ("current", "both"):
            ev = by.get((model, prompt, "current", cond), [])
            pairs = [(closed[r["idx"]]["p_prior"], r["pred_role"] == "prior") for r in ev if r["idx"] in closed]
            if pairs:
                x, y = zip(*pairs)
                hi = [b for a, b in pairs if a >= 0.5]
                lo = [b for a, b in pairs if a < 0.5]
                print(f"[mechanism] cond={cond}: AUC(closed p_prior -> keeps prior)={logistic_auc(x, y):.3f}; "
                      f"persist rate | closed p_prior>=.5: {sum(hi)/max(len(hi),1):.3f} (n={len(hi)}), "
                      f"<.5: {sum(lo)/max(len(lo),1):.3f} (n={len(lo)})")

        # Decomposition on current-variant queries
        g = lambda c: by.get((model, prompt, "current", c), [])
        if g("current") and g("rag"):
            acc_or = sum(r["correct"] for r in g("current")) / len(g("current"))
            rag = g("rag")
            hit = [r for r in rag if r["rag_has_cur"]]
            miss = [r for r in rag if not r["rag_has_cur"]]
            print(f"[decomp] oracle acc={acc_or:.3f} -> integration error={1-acc_or:.3f}; "
                  f"RAG acc when current doc retrieved={sum(r['correct'] for r in hit)/max(len(hit),1):.3f} (n={len(hit)}), "
                  f"when not={sum(r['correct'] for r in miss)/max(len(miss),1):.3f} (n={len(miss)})")


if __name__ == "__main__":
    main(sys.argv[1:])


def artifact_controlled(paths):
    """Re-run the key numbers on items where the options-only control does NOT pick the current option."""
    rows = load_rows(paths)
    for model, prompt in sorted({(r["model"], r["prompt"]) for r in rows}):
        oo = {r["idx"]: r for r in rows if r["model"] == model and r["prompt"] == prompt
              and r["variant"] == "current" and r["condition"] == "options_only"}
        if not oo:
            continue
        hard = {i for i, r in oo.items() if r["pred_role"] != "cur"}
        print(f"\n--- artifact-controlled subset ({len(hard)}/{len(oo)} items where options-only does not pick current) | {model} | {prompt}")
        for v in ("current", "historical"):
            for c in ORDER[1:]:
                rs = [r for r in rows if r["model"] == model and r["prompt"] == prompt and r["variant"] == v
                      and r["condition"] == c and r["idx"] in hard]
                if rs:
                    acc = boot_ci([float(r["correct"]) for r in rs])
                    pp = sum(r["pred_role"] == "prior" for r in rs) / len(rs)
                    pc = sum(r["pred_role"] == "cur" for r in rs) / len(rs)
                    print(f"{v:10s} {c:11s} acc {fmt(acc)}  prior {100*pp:5.1f}  current {100*pc:5.1f}")
        # mechanism controlling for option plausibility: stratify by options-only p_prior
        closed = {r["idx"]: r for r in rows if r["model"] == model and r["prompt"] == prompt
                  and r["variant"] == "current" and r["condition"] == "closed"}
        orc = [r for r in rows if r["model"] == model and r["prompt"] == prompt
               and r["variant"] == "current" and r["condition"] == "current"]
        for lo, hi in ((0, 0.2), (0.2, 0.5), (0.5, 1.01)):
            sub = [r for r in orc if lo <= oo[r["idx"]]["p_prior"] < hi]
            if len(sub) < 10:
                continue
            x = [closed[r["idx"]]["p_prior"] for r in sub]
            y = [r["pred_role"] == "prior" for r in sub]
            print(f"[mechanism | options-only p_prior in [{lo},{hi})] n={len(sub)} AUC(closed p_prior -> keeps prior)={logistic_auc(x, y):.3f}")


if __name__ == "__main__" and len(sys.argv) > 1:
    artifact_controlled(sys.argv[1:])
