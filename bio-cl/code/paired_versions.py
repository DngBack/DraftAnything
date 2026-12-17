"""Run from bio-cl after audit_evaluation.py --split-scheme component.

Reuse the dev choices for mean accuracy. Never optimize on the pair metric.
"""
import json
from pathlib import Path

import numpy as np

from make_tables import MODELS, SUPPORT, TEMPO, load_meta, load_results, predict
from splits import guideline_components, split_of


def matched(meta, groups):
    ids = []
    for i in sorted(groups):
        cur, old = meta[i, "current"], meta[i, "historical"]
        if split_of(groups[i]) != "test" or not old["hist_valid"]:
            continue
        if not (cur["year_current"] > cur["year_prior"]
                and cur["question"].replace(str(cur["year_current"]), str(cur["year_prior"])) == old["question"]
                and cur["options"] == old["options"] and cur["role"] == old["role"]
                and cur["evidence"]["both"] == old["evidence"]["both"]
                and cur["role"][cur["gold"]] == "cur" and old["role"][old["gold"]] == "prior"):
            raise ValueError(f"Unmatched pair {i}")
        ids.append(i)
    return ids


def joint(out, ids):
    return np.array([out[i, "current"][0] and out[i, "historical"][0] for i in ids])


def cluster_ci(delta, group_ids, seed=2027):
    _, ix = np.unique(group_ids, return_inverse=True)
    totals = np.bincount(ix, weights=delta)
    sizes = np.bincount(ix)
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(sizes), size=(20000, len(sizes)))
    means = totals[samples].sum(axis=1) / sizes[samples].sum(axis=1)
    return np.quantile(means, [.025, .975])


def freeform(meta, groups):
    """Restrict legacy test to components absent from the entire legacy tuning set."""
    with open("results/ff_dev_judged.jsonl") as f:
        dev = {r["idx"] for r in map(json.loads, f)}
    exclude = {groups[i] for i in dev}
    ids = [i for i in sorted(groups) if groups[i] not in exclude and meta[i, "historical"]["hist_valid"]]
    group_ids = [groups[i] for i in ids]
    report = ["## Free-form sensitivity", "",
              f"Legacy test after excluding all components seen in legacy dev and all invalid pairs. "
              f"{len(ids)} pairs in {len(set(group_ids))} components. Different sample from MCQ. "
              "Fixed generation settings. Agreement with judge references only.", "",
              "| Generator / judge | Both | Route | CAD | RCD | RCD minus CAD (pp) | 95% CI |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for name, path in [("8B / Qwen", "ff_test_cands_judged"), ("14B / Qwen", "ff14_test_judged"),
                       ("8B / Mistral", "ff_test_judged_mistral")]:
        with open(f"results/{path}.jsonl") as f:
            rows = list(map(json.loads, f))
        test = {r["idx"] for r in rows}
        if dev & test or dev | test != set(groups):
            raise ValueError("Inconsistent legacy split")
        outcomes = []
        for method, alpha in [("both", 0), ("route", 0), ("cad", 4), ("rcd", 2)]:
            out = {}
            for r in rows:
                if r["method"] != method:
                    continue
                key = (r["idx"], r["variant"])
                if r["alpha"] != alpha or key in out:
                    raise ValueError(f"Unexpected settings in {path}")
                out[key] = (r["label"] == ("CURRENT" if key[1] == "current" else "PRIOR"),)
            outcomes.append(joint(out, ids))
        delta = outcomes[-1].astype(int) - outcomes[-2].astype(int)
        lo, hi = 100 * cluster_ci(delta, group_ids)
        cells = [name] + [f"{100*x.mean():.1f}" for x in outcomes]
        report.append("| " + " | ".join(cells + [f"{100*delta.mean():.1f}", f"[{lo:.1f}, {hi:.1f}]"]) + " |")
    return report + [""]


def main():
    meta = load_meta(TEMPO)
    groups = guideline_components(list(meta.values()))
    pairs = matched(meta, groups)
    with open(SUPPORT) as f:
        supported = {r["idx"] for r in map(json.loads, f)
                     if min(r["cur_supported"], r["prior_supported"]) >= .5}
    audit = json.loads(Path("results/evaluation_audit_component.json").read_text())
    if audit["split_scheme"] != "component":
        raise ValueError("Expected component split")
    choices = {r["model"]: r for r in audit["comparisons"]
               if r["dataset"] == "TempoMed" and r["baseline"] == "cad"}
    lines = [r"\begin{table*}[t]\centering\small",
             r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{lrrrrrrr}",
             r"\toprule", r" & \multicolumn{2}{c}{Both versions shown} & "
             r"\multicolumn{4}{c}{Both queries correct (\%)} & RCD $-$ CAD \\",
             r"Model & New/New & Old/Old & Both & Route & CAD & RCD & 95\% CI (pp) \\", r"\midrule"]
    report = ["# TempoMed paired queries", "",
              "Retrospective analysis on the component test split. Full-dev settings apply to both subsets.",
              "New/New and Old/Old count repeated choices under both-version prompting. "
              "Joint accuracy requires both answers correct. CIs use 20,000 paired component resamples, "
              "seed 2027, with no multiplicity adjustment.", ""]
    for label, ids in [("All", pairs), ("Judge-supported", [i for i in pairs if i in supported])]:
        group_ids = [groups[i] for i in ids]
        title = f"{label} ({len(ids)} pairs, {len(set(group_ids))} components)"
        report += [f"## {title}", "", "| Model | New/New | Old/Old | Both | Route | CAD | RCD | Gain (pp) | 95% CI |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for path, name in MODELS:
            d = load_results(path, meta)
            c = choices[name]
            methods = [("both", 0), ("route", 0), ("cad", c["baseline_alpha"]), (c["positive"], c["alpha"])]
            keep = set(ids).__contains__
            predictions = [predict(d, meta, method, a, None, keep) for method, a in methods]
            outcomes = [joint(out, ids) for out in predictions]
            same = [np.mean([all(predictions[0][i, v][1] == role for v in ("current", "historical"))
                             for i in ids]) for role in ("cur", "prior")]
            delta = outcomes[3].astype(int) - outcomes[2].astype(int)
            lo, hi = 100 * cluster_ci(delta, group_ids)
            cells = [name] + [f"{100*x:.1f}" for x in same + [o.mean() for o in outcomes]]
            ci = f"[{lo:.1f}, {hi:.1f}]"
            report.append("| " + " | ".join(cells + [f"{100*delta.mean():.1f}", ci]) + " |")
            if label == "All":
                lines.append(" & ".join(cells + [ci]) + r" \\")
        report.append("")
    lines += [r"\bottomrule\end{tabular}\end{adjustbox}",
              r"\caption{Paired accuracy on " + str(len(pairs)) + r" TempoMed items in the component test split. "
              r"New/New and Old/Old give the percentages of pairs for which the model selects the newer or older "
              r"recommendation twice with both versions shown. Both, Route, CAD and RCD require two correct answers. "
              r"Intervals for gains in percentage points use 20,000 paired component bootstrap samples (unadjusted).}",
              r"\label{tab:pairs}\end{table*}"]
    Path("paper/generated/paired_versions.tex").write_text("\n".join(lines) + "\n")
    report.extend(freeform(meta, groups))
    Path("results/PAIRED_VERSIONS.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
