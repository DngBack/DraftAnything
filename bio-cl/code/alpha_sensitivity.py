"""Sensitivity of CAD and RCD to alpha (TempoMed, MCQ, all items).

Reports dev and test mean accuracy (current+historical)/2 for every alpha in the grid. This is an analysis
of robustness only; the main tables use the alpha selected on the dev split.

Usage: python alpha_sensitivity.py conditions.jsonl out_prefix results/*_v2.jsonl
"""
import json
import sys
from collections import defaultdict

from interventions import ALPHAS, combine, split_of

NAMES = {"Qwen/Qwen3-4B": "Qwen3-4B", "Qwen/Qwen3-8B": "Qwen3-8B", "Qwen/Qwen3-14B": "Qwen3-14B",
         "Qwen/Qwen3-32B-FP8": "Qwen3-32B", "allenai/OLMo-2-1124-13B-Instruct": "OLMo-2-13B",
         "mistralai/Mistral-Small-3.2-24B-Instruct-2506": "Mistral-24B", "microsoft/phi-4": "Phi-4"}


def curves(meta, d):
    items = [(i, v) for (i, v) in {(i, v) for (i, v, c) in d}
             if meta[(i, v)]["variant"] == "current" or meta[(i, v)]["hist_valid"]]
    out = {}
    for method in ("cad", "rcd"):
        for split in ("dev", "test"):
            ys = []
            for a in ALPHAS:
                acc = defaultdict(list)
                for i, v in items:
                    m = meta[(i, v)]
                    if split_of(m["pmid_current"]) != split:
                        continue
                    tgt, oth = ("current", "prior") if v == "current" else ("prior", "current")
                    rt, ro, rc = (d.get((i, v, c)) for c in (tgt, oth, "closed"))
                    if None in (rt, ro, rc):
                        continue
                    neg = rc if method == "cad" else ro
                    acc[v].append(combine(rt["prob"], neg["prob"], a) == m["gold"])
                ys.append(100 * (sum(acc["current"]) / len(acc["current"]) +
                                 sum(acc["historical"]) / len(acc["historical"])) / 2)
            out[(method, split)] = ys
    return out


def main(argv):
    meta = {(r["idx"], r["variant"]): r for r in map(json.loads, open(argv[0]))}
    prefix = argv[1]
    by = defaultdict(dict)
    for p in argv[2:]:
        for r in map(json.loads, open(p)):
            if r.get("prompt", "plain") == "plain":
                by[r["model"]][(r["idx"], r["variant"], r["condition"])] = r
    res = {}
    for model, d in sorted(by.items()):
        name = NAMES.get(model, model)
        res[name] = curves(meta, d)
        c = res[name]
        best_dev = ALPHAS[max(range(len(ALPHAS)), key=lambda k: c[("rcd", "dev")][k])]
        above = [a for a, y in zip(ALPHAS, c[("rcd", "test")]) if y > max(c[("cad", "test")])]
        print(f"{name:12s} RCD test@a=0 {c[('rcd','test')][0]:.1f}  max RCD test {max(c[('rcd','test')]):.1f}  "
              f"max CAD test {max(c[('cad','test')]):.1f}  dev-best a={best_dev}  "
              f"RCD > best-CAD for a in [{min(above) if above else '-'}, {max(above) if above else '-'}] "
              f"({len(above)}/{len(ALPHAS)} grid points)")
    json.dump({n: {f"{m}_{s}": ys for (m, s), ys in c.items()} | {"alphas": ALPHAS} for n, c in res.items()},
              open(prefix + ".json", "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(9.0, 4.2), sharex=True)
    xs = [a if a > 0 else 0.125 for a in ALPHAS]
    order = [n for n in NAMES.values() if n in res] + [n for n in res if n not in NAMES.values()]
    for ax, name in zip(axes.flat, order):
        c = res[name]
        ax.plot(xs, c[("rcd", "test")], color="#1f5fa8", lw=1.6, label="RCD")
        ax.plot(xs, c[("cad", "test")], color="#c0632b", lw=1.6, ls="--", label="CAD")
        ax.axhline(c[("rcd", "test")][0], color="#888888", lw=0.8, ls=":", label="route ($\\alpha=0$)")
        ax.set_xscale("log", base=2)
        ax.set_title(name, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
    for ax in axes.flat[len(order):]:
        ax.axis("off")
    for ax in axes[1]:
        ax.set_xlabel("$\\alpha$ (log scale; leftmost point $=0$)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("test mean acc. (%)", fontsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(prefix + ".pdf")
    print("wrote", prefix + ".pdf")


if __name__ == "__main__":
    main(sys.argv[1:])
