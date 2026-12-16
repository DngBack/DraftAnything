"""Generate LaTeX tables for the paper directly from result files (no hand-copied numbers).

Usage: python code/make_tables.py
Writes paper/generated/{conditions,interventions,mechanism,driftmed}.tex
"""
import hashlib
import json
import math
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, "code")
from interventions import ALPHAS, combine, mcnemar_p  # noqa: E402

OUT = "paper/generated"
TEMPO = "data/processed/tempomed_conditions.jsonl"
SUPPORT = "results/support_qwen3_32b.jsonl"
MODELS = [  # (result file, display name)
    ("results/qwen3_4b_v2.jsonl", "Qwen3-4B"),
    ("results/qwen3_8b_v2.jsonl", "Qwen3-8B"),
    ("results/qwen3_14b_v2.jsonl", "Qwen3-14B"),
    ("results/qwen3_32b_v2.jsonl", "Qwen3-32B"),
    ("results/olmo2_13b_v2.jsonl", "OLMo-2-13B"),
    ("results/mistral24b_v2.jsonl", "Mistral-24B"),
    ("results/phi4_v2.jsonl", "Phi-4"),
]
DM = [("results/dm_qwen3_4b.jsonl", "Qwen3-4B"), ("results/dm_qwen3_8b.jsonl", "Qwen3-8B"),
      ("results/dm_qwen3_14b.jsonl", "Qwen3-14B"), ("results/dm_qwen3_32b.jsonl", "Qwen3-32B"),
      ("results/dm_olmo2_13b.jsonl", "OLMo-2-13B"), ("results/dm_mistral24b.jsonl", "Mistral-24B"),
      ("results/dm_phi4.jsonl", "Phi-4")]


def load_meta(path):
    return {(r["idx"], r["variant"]): r for r in map(json.loads, open(path))}


def split_of(pmid):
    return "dev" if int(hashlib.md5(pmid.encode()).hexdigest(), 16) % 3 == 0 else "test"


def load_results(path, meta):
    d = {}
    for r in map(json.loads, open(path)):
        m = meta[(r["idx"], r["variant"])]
        if r["variant"] == "historical" and not m.get("hist_valid", True):
            continue
        d[(r["idx"], r["variant"], r["condition"])] = r
    return d


def predict(d, meta, method, a, split, keep):
    out = {}
    for (i, v, c) in d:
        if c != "both":
            continue
        m = meta[(i, v)]
        if (split and split_of(m["pmid_current"]) != split) or not keep(i):
            continue
        tgt, oth = ("current", "prior") if v == "current" else ("prior", "current")
        rb, rt, ro, rc = (d.get((i, v, x)) for x in ("both", tgt, oth, "closed"))
        if None in (rb, rt, ro, rc):
            continue
        if method == "both":
            p = rb["pred"]
        elif method == "route":
            p = rt["pred"]
        elif method == "cad":
            p = combine(rt["prob"], rc["prob"], a)
        elif method == "rcd":
            p = combine(rt["prob"], ro["prob"], a)
        else:  # rcd_both
            p = combine(rb["prob"], ro["prob"], a)
        out[(i, v)] = (p == m["gold"], m["role"][p])
    return out


def mean_acc(p):
    vals = []
    for v in ("current", "historical"):
        xs = [c for (i, vv), (c, _) in p.items() if vv == v]
        vals.append(sum(xs) / len(xs))
    return sum(vals) / 2


def acc(p, v):
    xs = [c for (i, vv), (c, _) in p.items() if vv == v]
    return 100 * sum(xs) / len(xs)


def wrong_version(p, v):
    bad = "prior" if v == "current" else "cur"
    xs = [r for (i, vv), (_, r) in p.items() if vv == v]
    return 100 * sum(x == bad for x in xs) / len(xs)


def interventions_rows(models, meta, keep_fn, label):
    lines = []
    for path, name in models:
        if not os.path.exists(path):
            continue
        d = load_results(path, meta)
        alpha = {m: 0.0 if m in ("both", "route") else
                 max(ALPHAS, key=lambda a: mean_acc(predict(d, meta, m, a, "dev", keep_fn)))
                 for m in ("both", "route", "cad", "rcd", "rcd_both")}
        # RCD's positive context (target-only vs both versions) is chosen on dev, like alpha
        pick = max(("rcd", "rcd_both"), key=lambda m: mean_acc(predict(d, meta, m, alpha[m], "dev", keep_fn)))
        res = {m: predict(d, meta, m, alpha[m], "test", keep_fn) for m in ("both", "route", "cad")}
        res["rcd"] = predict(d, meta, pick, alpha[pick], "test", keep_fn)
        best_base = max(("both", "route", "cad"), key=lambda m: mean_acc(res[m]))
        keys = res["rcd"].keys() & res[best_base].keys()
        b = sum(res["rcd"][k][0] and not res[best_base][k][0] for k in keys)
        c = sum(res[best_base][k][0] and not res["rcd"][k][0] for k in keys)
        pv = mcnemar_p(b, c)
        cells = []
        for m in ("both", "route", "cad", "rcd"):
            s = f"{acc(res[m], 'current'):.1f} / {acc(res[m], 'historical'):.1f} / {100*mean_acc(res[m]):.1f}"
            cells.append(f"\\textbf{{{s}}}" if m == "rcd" else s)
        star = "$^{***}$" if pv < 1e-3 else "$^{**}$" if pv < 1e-2 else "$^{*}$" if pv < 0.05 else ""
        dag = "$^{\\dagger}$" if pick == "rcd_both" else ""
        lines.append(f"{name}{dag} & {' & '.join(cells)}{star} \\\\")
    return lines


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = load_meta(TEMPO)
    sup = {json.loads(l)["idx"]: json.loads(l) for l in open(SUPPORT)}
    answerable = lambda i: sup[i]["cur_supported"] >= 0.5 and sup[i]["prior_supported"] >= 0.5

    # Table: interventions
    L = ["\\begin{table*}[t]\\centering\\small", "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{lcccc}", "\\toprule",
         "Model & Both versions & Route & CAD & RCD (ours) \\\\", "\\midrule",
         "\\multicolumn{5}{l}{\\textit{TempoMed, all test items (current / historical / mean accuracy)}} \\\\"]
    L += interventions_rows(MODELS, meta, lambda i: True, "all")
    L += ["\\midrule", "\\multicolumn{5}{l}{\\textit{TempoMed, answerable subset (evidence supports both versions)}} \\\\"]
    L += interventions_rows(MODELS, meta, answerable, "answerable")
    if all(os.path.exists(p) for p, _ in DM[:1]):
        dmeta = load_meta("data/processed/driftmed_versioned.jsonl")
        L += ["\\midrule", "\\multicolumn{5}{l}{\\textit{DriftMed-Versioned (binary, synthetic years)}} \\\\"]
        L += interventions_rows(DM, dmeta, lambda i: True, "dm")
    L += ["\\bottomrule", "\\end{tabular}\\end{adjustbox}",
          "\\caption{Accuracy (\\%) on current-version queries / historical-version queries / their mean, on the held-out "
          "test split (grouped by guideline). $\\alpha$ for CAD and RCD is tuned on the dev split. Stars: exact McNemar "
          "test of RCD against the strongest baseline in the row. RCD's positive context (target version only, or both versions; $^{\\dagger}$) is selected on the dev split ($^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$).}",
          "\\label{tab:interventions}", "\\end{table*}"]
    open(f"{OUT}/interventions.tex", "w").write("\n".join(L) + "\n")

    # Table: evidence conditions (all items, both variants)
    conds = [("options_only", "Options only"), ("closed", "Closed-book"), ("prior", "Prior version"),
             ("current", "Current version"), ("both", "Both versions"), ("rag", "BM25 RAG"), ("rag_latest", "RAG, latest-first")]
    L = ["\\begin{table*}[t]\\centering\\small", "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{l" + "cc" * len(conds) + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in conds) + " \\\\",
         " & " + " & ".join("Cur & Hist" for _ in conds) + " \\\\", "\\midrule"]
    for path, name in MODELS:
        if not os.path.exists(path):
            continue
        d = load_results(path, meta)
        cells = []
        for c, _ in conds:
            for v in ("current", "historical"):
                xs = [r["correct"] for (i, vv, cc), r in d.items() if vv == v and cc == c]
                cells.append(f"{100*sum(xs)/len(xs):.1f}" if xs else "--")
        L.append(f"{name} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}\\end{adjustbox}",
          "\\caption{Accuracy (\\%) on TempoMed under each evidence condition for current-version (Cur) and "
          "historical-version (Hist) queries, all items.}", "\\label{tab:conditions}", "\\end{table*}"]
    open(f"{OUT}/conditions.tex", "w").write("\n".join(L) + "\n")

    # Mechanism: closed-book belief in the prior option predicts persistence under current-version evidence
    L = ["\\begin{table}[t]\\centering\\small", "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{lccc}", "\\toprule",
         "Model & AUC & Persist$\\mid p_{\\text{prior}}{\\ge}.5$ & Persist$\\mid p_{\\text{prior}}{<}.5$ \\\\", "\\midrule"]
    for path, name in MODELS:
        if not os.path.exists(path):
            continue
        d = load_results(path, meta)
        pairs = [(d[(i, "current", "closed")]["p_prior"], d[(i, "current", "current")]["pred_role"] == "prior")
                 for (i, v, c) in d if v == "current" and c == "current" and (i, "current", "closed") in d]
        pos = [x for x, y in pairs if y]
        neg = [x for x, y in pairs if not y]
        auc = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))
        hi = [y for x, y in pairs if x >= .5]
        lo = [y for x, y in pairs if x < .5]
        L.append(f"{name} & {auc:.2f} & {100*sum(hi)/len(hi):.1f} ({len(hi)}) & {100*sum(lo)/len(lo):.1f} ({len(lo)}) \\\\")
    L += ["\\bottomrule", "\\end{tabular}\\end{adjustbox}",
          "\\caption{Parametric persistence. AUC of the closed-book probability of the prior-version option for "
          "predicting that the model still picks it when given only current-version evidence; persistence rates (\\%, n) "
          "split at $p_{\\text{prior}}=.5$.}", "\\label{tab:mechanism}", "\\end{table}"]
    open(f"{OUT}/mechanism.tex", "w").write("\n".join(L) + "\n")
    # Table: realistic retrieval (plain pooled RAG vs version-aware VRAG)
    import contextlib, io
    from rag_interventions import main as rag_main
    names = {"results/qwen3_4b": "Qwen3-4B", "results/qwen3_8b": "Qwen3-8B", "results/qwen3_14b": "Qwen3-14B",
             "results/qwen3_32b": "Qwen3-32B", "results/olmo2_13b": "OLMo-2-13B", "results/mistral24b": "Mistral-24B",
             "results/phi4": "Phi-4"}
    L = ["\\begin{table}[t]\\centering\\small", "\\setlength{\\tabcolsep}{3.5pt}", "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{lcccccc}", "\\toprule",
         "& RAG & Latest & \\multicolumn{4}{c}{VRAG (version-aware)} \\\\", "\\cmidrule(lr){4-7}",
         "Model & all & first & all & Route & CAD & RCD \\\\", "\\midrule"]
    for stem, name in names.items():
        if not (os.path.exists(stem + "_vrag.jsonl") and os.path.exists(stem + "_ragsplit.jsonl")):
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            r1 = list(rag_main(TEMPO, [stem + "_v2.jsonl", stem + "_ragsplit.jsonl"], "rag").values())[0]
            r2 = list(rag_main(TEMPO, [stem + "_v2.jsonl", stem + "_vrag.jsonl"], "vrag").values())[0]
        sc = lambda r, m: 100 * r["scores"][m][0]
        pmax = max(r2["p"]["rag_route"], r2["p"]["rag_cad"])
        star = "$^{***}$" if pmax < 1e-3 else "$^{**}$" if pmax < 1e-2 else "$^{*}$" if pmax < 0.05 else ""
        L.append(f"{name} & {sc(r1,'rag'):.1f} & {sc(r1,'rag_latest'):.1f} & {sc(r2,'rag'):.1f} & {sc(r2,'rag_route'):.1f} & "
                 f"{sc(r2,'rag_cad'):.1f} & \\textbf{{{sc(r2,'rag_rcd'):.1f}}}{star} \\\\")
    L += ["\\bottomrule", "\\end{tabular}\\end{adjustbox}",
          "\\caption{Realistic retrieval without benchmark version labels: mean of current- and historical-query accuracy "
          "(\\%) on the test split. RAG: pooled BM25 top-5; Latest first: same passages ordered newest first. VRAG groups "
          "passages using only publication years and the year in the question. Stars: McNemar test of RCD against both "
          "Route and CAD (larger $p$ shown).}", "\\label{tab:vrag}", "\\end{table}"]
    open(f"{OUT}/vrag.tex", "w").write("\n".join(L) + "\n")
    print("tables written to", OUT)


if __name__ == "__main__":
    main()
