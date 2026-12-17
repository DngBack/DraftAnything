"""Interventions in the pooled RAG and query-type-assisted VRAG settings.

Evidence comes from pooled BM25 retrieval; VRAG uses benchmark query type as well as publication years and the
year stated in the question (see add_rag_split.py).
  rag        : all retrieved passages
  rag_latest : all retrieved passages, newest first
  rag_route  : only the target-year group
  rag_cad    : (1+a) log p(.|target group) - a log p(.|no evidence)
  rag_rcd    : (1+a) log p(.|target group) - a log p(.|other passages)   (falls back to no evidence if empty)
alpha tuned on the dev split (grouped by current-guideline PMID), reported on test.

Usage: python rag_interventions.py <conditions.jsonl> <results files...>
"""
import json
import sys
from collections import defaultdict

sys.path.insert(0, "code")
from interventions import ALPHAS, combine, mcnemar_p, split_of  # noqa: E402

METHODS = ("rag", "rag_latest", "rag_route", "rag_cad", "rag_rcd")


def main(cond_path, paths, prefix="rag"):
    T, O, A = f"{prefix}_tgt", f"{prefix}_oth", ("rag" if prefix == "rag" else f"{prefix}_all")
    meta = {(r["idx"], r["variant"]): r for r in map(json.loads, open(cond_path))}
    results = {}
    by = defaultdict(dict)
    for p in paths:
        for r in map(json.loads, open(p)):
            by[r["model"]][(r["idx"], r["variant"], r["condition"])] = r
    for model, d in sorted(by.items()):
        items = sorted({(i, v) for (i, v, c) in d if meta[(i, v)]["variant"] == "current" or meta[(i, v)]["hist_valid"]})
        if not any(c == T for (_, _, c) in d):
            continue

        def preds(m, a, split):
            out = {}
            for i, v in items:
                mm = meta[(i, v)]
                if split_of(mm["pmid_current"]) != split:
                    continue
                g = {"rag": d.get((i, v, A)), "rag_latest": d.get((i, v, "rag_latest")), "rag_tgt": d.get((i, v, T)),
                     "rag_oth": d.get((i, v, O)), "closed": d.get((i, v, "closed"))}
                if None in (g["rag"], g["rag_latest"], g["rag_tgt"], g["closed"]):
                    continue
                neg = g["rag_oth"] if (g["rag_oth"] and mm["evidence"][O]) else g["closed"]
                pred = {"rag": lambda: g["rag"]["pred"], "rag_latest": lambda: g["rag_latest"]["pred"],
                        "rag_route": lambda: g["rag_tgt"]["pred"],
                        "rag_cad": lambda: combine(g["rag_tgt"]["prob"], g["closed"]["prob"], a),
                        "rag_rcd": lambda: combine(g["rag_tgt"]["prob"], neg["prob"], a)}[m]()
                out[(i, v)] = pred == mm["gold"]
            return out

        def score(p):
            accs = [sum(c for (i, vv), c in p.items() if vv == v) / max(1, sum(1 for (i, vv) in p if vv == v))
                    for v in ("current", "historical")]
            return sum(accs) / 2, accs

        alpha = {m: 0.0 if m in ("rag", "rag_latest", "rag_route") else max(ALPHAS, key=lambda a: score(preds(m, a, "dev"))[0])
                 for m in METHODS}
        test = {m: preds(m, alpha[m], "test") for m in METHODS}
        print(f"\n=== {model} | pooled {prefix} (rag = all {prefix} passages)")
        for m in METHODS:
            mean, (c, h) = score(test[m])
            print(f"{m:10s} a={alpha[m]:4.1f} | cur {100*c:5.1f} | hist {100*h:5.1f} | mean {100*mean:5.1f}")
        pv = {}
        for base in ("rag", "rag_route", "rag_cad"):
            ks = test["rag_rcd"].keys() & test[base].keys()
            b = sum(test["rag_rcd"][k] and not test[base][k] for k in ks)
            c = sum(test[base][k] and not test["rag_rcd"][k] for k in ks)
            pv[base] = mcnemar_p(b, c)
            print(f"  McNemar rag_rcd vs {base}: {b} vs {c}, p={pv[base]:.2e}")
        results[model] = {"scores": {m: score(test[m]) for m in METHODS}, "alpha": alpha, "p": pv}
    return results


if __name__ == "__main__":
    args = sys.argv[1:]
    prefix = "rag"
    if args[0] == "--prefix":
        prefix, args = args[1], args[2:]
    main(args[0], args[1:], prefix)
