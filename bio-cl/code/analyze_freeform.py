"""Summarise judged free-form generations.

Per method: current accuracy (label CURRENT on current queries), historical accuracy (label PRIOR on
historical queries), their mean, and the share of historical answers labelled CURRENT (recency override).
Invalid historical queries (hist_valid false) are excluded. McNemar tests compare rcd with each baseline
on the pooled current+historical items.

Usage: python analyze_freeform.py conditions.jsonl judged.jsonl
"""
import json
import sys

from interventions import mcnemar_p


def main(cond_path, judged_path):
    meta = {(r["idx"], r["variant"]): r for r in map(json.loads, open(cond_path))}
    d = {}
    for r in map(json.loads, open(judged_path)):
        m = meta[(r["idx"], r["variant"])]
        if r["variant"] == "historical" and not m["hist_valid"]:
            continue
        gold = "CURRENT" if r["variant"] == "current" else "PRIOR"
        d.setdefault(r["method"], {})[(r["idx"], r["variant"])] = (r["label"] == gold, r["label"])
    print(f"{'method':7s} {'cur':>6s} {'hist':>6s} {'mean':>6s} {'hist->new':>9s}   n")
    for meth in ("closed", "route", "both", "cad", "rcd"):
        if meth not in d:
            continue
        x = d[meth]
        acc = {v: 100 * sum(c for (i, vv), (c, _) in x.items() if vv == v) /
               sum(1 for (i, vv) in x if vv == v) for v in ("current", "historical")}
        his = [lab for (i, vv), (_, lab) in x.items() if vv == "historical"]
        print(f"{meth:7s} {acc['current']:6.1f} {acc['historical']:6.1f} "
              f"{(acc['current'] + acc['historical']) / 2:6.1f} {100 * his.count('CURRENT') / len(his):9.1f}   {len(x)}")
    if "rcd" in d:
        for base in ("both", "route", "cad"):
            if base not in d:
                continue
            keys = d["rcd"].keys() & d[base].keys()
            b = sum(d["rcd"][k][0] and not d[base][k][0] for k in keys)
            c = sum(d[base][k][0] and not d["rcd"][k][0] for k in keys)
            print(f"  McNemar rcd vs {base}: rcd-only={b} {base}-only={c} p={mcnemar_p(b, c):.2e}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
