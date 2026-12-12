"""Offline evaluation of decoding-time interventions from stored option distributions.

Methods (target version = the guideline version the question asks about: current guideline for
current queries, prior guideline for historical queries):
  both     : both versions in context
  route    : only the target version's evidence (metadata routing rule)
  cad      : (1+a) log p(.|target ev) - a log p(.|no evidence)          [Shi et al. 2024]
  rcd      : (1+a) log p(.|target ev) - a log p(.|other-version ev)     [proposed]

Requires result files produced with processed (restricted-to-letters) logprobs, so every option has a
finite probability. alpha is tuned on a dev split grouped by current-guideline PMID and reported on the
held-out test split, with bootstrap CIs and an exact McNemar test of RCD vs each baseline.

Usage: python interventions.py <conditions.jsonl> [--support support.jsonl] <results.jsonl> [...]
"""
import hashlib
import json
import math
import random
import sys
from collections import defaultdict

ALPHAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0]
L = "ABCDE"
METHODS = ("both", "route", "cad", "rcd", "rcd_both", "rcd_dev")


def split_of(pmid):
    return "dev" if int(hashlib.md5(pmid.encode()).hexdigest(), 16) % 3 == 0 else "test"


def combine(p_pos, p_neg, a):
    s = {k: (1 + a) * math.log(max(p_pos[k], 1e-12)) - a * math.log(max(p_neg[k], 1e-12)) for k in p_pos}
    return max(s, key=s.get)


def mcnemar_p(b, c):
    """Exact two-sided binomial test on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot(xs, n=2000, seed=0):
    rng = random.Random(seed)
    m = len(xs)
    ms = sorted(sum(xs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def main(argv):
    cond_path = argv[0]
    support = None
    rest = argv[1:]
    if rest and rest[0] == "--support":
        support = {json.loads(l)["idx"]: json.loads(l) for l in open(rest[1])}
        rest = rest[2:]
    meta = {(r["idx"], r["variant"]): r for r in map(json.loads, open(cond_path))}

    rows = [json.loads(l) for p in rest for l in open(p)]
    by = defaultdict(dict)
    for r in rows:
        by[(r["model"], r["prompt"])][(r["idx"], r["variant"], r["condition"])] = r

    subsets = {"all": lambda i: True}
    if support:
        subsets["answerable"] = lambda i: support[i]["cur_supported"] >= 0.5 and support[i]["prior_supported"] >= 0.5

    for (model, prompt), d in sorted(by.items()):
        items = sorted({(i, v) for (i, v, c) in d
                        if meta[(i, v)]["variant"] == "current" or meta[(i, v)]["hist_valid"]})

        def preds(method, a, split, keep):
            out = {}
            for i, v in items:
                m = meta[(i, v)]
                if split_of(m["pmid_current"]) != split or not keep(i):
                    continue
                tgt, oth = ("current", "prior") if v == "current" else ("prior", "current")
                rb, rt, ro, rc = (d.get((i, v, c)) for c in ("both", tgt, oth, "closed"))
                if None in (rb, rt, ro, rc):
                    continue
                pred = {"both": lambda: rb["pred"], "route": lambda: rt["pred"],
                        "cad": lambda: combine(rt["prob"], rc["prob"], a),
                        "rcd": lambda: combine(rt["prob"], ro["prob"], a),
                        "rcd_both": lambda: combine(rb["prob"], ro["prob"], a)}[method]()
                out[(i, v)] = (pred == m["gold"], m["role"][pred])
            return out

        def score(p):
            accs = {}
            for v in ("current", "historical"):
                xs = [c for (i, vv), (c, _) in p.items() if vv == v]
                accs[v] = sum(xs) / max(len(xs), 1)
            return (accs["current"] + accs["historical"]) / 2

        for sname, keep in subsets.items():
            print(f"\n=== {model} | {prompt} | subset={sname}")
            base = [m for m in METHODS if m != "rcd_dev"]
            best_alpha = {m: (0.0 if m in ("both", "route") else
                              max(ALPHAS, key=lambda a: score(preds(m, a, "dev", keep)))) for m in base}
            # rcd_dev: choose the positive context (target-only vs both) AND alpha on dev only
            dev_pick = max(("rcd", "rcd_both"), key=lambda m: score(preds(m, best_alpha[m], "dev", keep)))
            best_alpha["rcd_dev"] = best_alpha[dev_pick]
            test = {m: preds(m, best_alpha[m], "test", keep) for m in base}
            test["rcd_dev"] = test[dev_pick]
            print(f"  [dev picks positive context: {dev_pick}]")
            print(f"{'method':6s} {'a':>4s} | {'cur acc [95% CI]':>20s} {'->old':>6s} | {'hist acc [95% CI]':>20s} {'->new':>6s} | mean")
            for m in METHODS:
                row = []
                for v, wrong in (("current", "prior"), ("historical", "cur")):
                    xs = [(c, role) for (i, vv), (c, role) in test[m].items() if vv == v]
                    acc = sum(c for c, _ in xs) / len(xs)
                    lo, hi = boot([float(c) for c, _ in xs])
                    row.append(f"{100*acc:5.1f} [{100*lo:4.1f},{100*hi:4.1f}] {100*sum(r == wrong for _, r in xs)/len(xs):6.1f}")
                print(f"{m:6s} {best_alpha[m]:4.1f} | {row[0]} | {row[1]} | {100*score(test[m]):5.1f}")
            n_cur = sum(1 for k in test['rcd'] if k[1] == 'current')
            n_his = sum(1 for k in test['rcd'] if k[1] == 'historical')
            for base in ("both", "route", "cad"):
                keys = test["rcd_dev"].keys() & test[base].keys()
                b = sum(test["rcd_dev"][k][0] and not test[base][k][0] for k in keys)
                c = sum(test[base][k][0] and not test["rcd_dev"][k][0] for k in keys)
                print(f"  McNemar rcd_dev vs {base}: rcd-only-correct={b} {base}-only-correct={c} p={mcnemar_p(b, c):.2e}")
            print(f"  n test: current={n_cur} historical={n_his}")


if __name__ == "__main__":
    main(sys.argv[1:])
