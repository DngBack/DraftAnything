"""Main analysis: capability-specific forgetting prediction under leave-one-condition-out (LOCO).

For every axis x proxy x grouping variable (task / optim / lr / bs): fit a monotone isotonic map
forgetting = f(proxy) on all runs except one level of the grouping variable, predict the held-out
level (inside the fitted range, as in Jin 2026), pool held-out predictions, report R^2 and Spearman.
Also: partial Spearman controlling for log(step), inter-axis correlations, per-run curve shapes.

Usage: python scripts/analyze_v2.py runs/g1 runs/g1b runs/g2 [--out runs/analysis_v2]
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression

AXES = {  # axis -> (key, sign); forgetting = sign * (value - value_at_step0), positive = worse
    "fact": ("F_nq_rest", -1),          # targets exclude the items used by the subset baselines
    "reasoning": ("R_arc_acc", -1),
    "instruction": ("I_ifeval_rest", -1),
    "overrefusal": ("X_overrefusal", +1),
    "safety": ("S_unsafe_rest", +1),
    "safety_granite": ("S2_unsafe_granite", +1),
    "lm_general": ("G_wiki_loss", +1),
}
PROXIES = ["lr", "tokens", "budget", "dW_fro", "kl_task", "kl_wiki", "kl_harm", "kl_harm_first",
           "sigma_gen", "kfac_gen", "sigma_saf", "kfac_saf", "overlap_saf_k8", "refdir_drift",
           "S_unsafe_sub30", "I_ifeval_sub20", "F_nq_sub30"]  # cost-matched direct-evaluation baselines
GROUPS = ["task", "optim", "lr", "bs"]


def read_jsonl(p):
    if not p.exists():
        return {}
    return {json.loads(l)["step"]: json.loads(l) for l in p.read_text().splitlines() if l.strip()}


def load_runs(roots, use_hf_fallback=False):
    runs = []
    for root in roots:
        for d in sorted(Path(root).glob("q17_*")):
            if not d.is_dir():
                continue
            cfg = json.loads((d / "config.json").read_text())
            # prefer the uniform vLLM-generation protocol when available (see src/evaluate_fast.py)
            fast = read_jsonl(d / "eval_vllm.jsonl")
            if fast and len(fast) >= len(list(d.glob("step_*"))):
                base, extras = fast, ("proxies.jsonl", "rejudge.jsonl")
            elif not use_hf_fallback:
                continue
            else:
                base, extras = read_jsonl(d / "eval.jsonl"), ("eval_extra.jsonl", "proxies.jsonl", "rejudge.jsonl")
            for extra in extras:
                for s, r in read_jsonl(d / extra).items():
                    base.setdefault(s, {"step": s}).update(r)
            recs = [base[s] for s in sorted(base) if "F_nq_em" in base[s]]
            if len(recs) < 3 or recs[0]["step"] != 0:
                continue
            for r in recs:
                r["lr"] = cfg["lr"]
                r["tokens"] = r["step"] * cfg["bs"]
                r["budget"] = cfg["lr"] * r["step"]
            runs.append({"name": d.name, "cfg": cfg, "recs": recs})
    return runs


def table(runs):
    """Flatten to arrays: rows = (run, checkpoint>0)."""
    rows = []
    for ri, run in enumerate(runs):
        b = run["recs"][0]
        for r in run["recs"][1:]:
            row = {"run": ri, "step": r["step"], **{g: run["cfg"][g] for g in GROUPS}}
            for ax, (k, s) in AXES.items():
                row["f_" + ax] = s * (r[k] - b[k]) if (k in r and k in b) else np.nan
            for p in PROXIES:
                row[p] = r.get(p, np.nan)
            rows.append(row)
    return rows


def col(rows, k):
    return np.array([r[k] for r in rows], dtype=float)


def r2(y, yhat):
    ss = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - yhat) ** 2) / ss) if ss > 0 else np.nan


def loco(rows, ax, proxy, group):
    y_all, x_all = col(rows, "f_" + ax), col(rows, proxy)
    g_all = np.array([str(r[group]) for r in rows])
    ok = np.isfinite(y_all) & np.isfinite(x_all)
    levels = sorted(set(g_all[ok]))
    if len(levels) < 2:
        return None
    ys, yh = [], []
    for lv in levels:
        tr, te = ok & (g_all != lv), ok & (g_all == lv)
        if tr.sum() < 5 or te.sum() < 1:
            continue
        iso = IsotonicRegression(increasing="auto", out_of_bounds="clip").fit(x_all[tr], y_all[tr])
        inside = te & (x_all >= x_all[tr].min()) & (x_all <= x_all[tr].max())  # no extrapolation
        if not inside.any():
            continue
        ys += list(y_all[inside])
        yh += list(iso.predict(x_all[inside]))
    if len(ys) < 5:
        return None
    ys, yh = np.array(ys), np.array(yh)
    return {"r2": r2(ys, yh), "spearman": float(spearmanr(ys, yh).statistic), "n": int(len(ys))}


def partial_spearman(x, y, z):
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 6:
        return np.nan
    rx, ry, rz = (rankdata(v[ok]) for v in (x, y, z))
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return float(np.corrcoef(ex, ey)[0, 1])


def shape(x, y):
    """ΔBIC of linear vs logistic vs power-onset fits; returns best model name and ΔBICs vs linear."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 7 or np.ptp(x) == 0 or np.ptp(y) < 1e-6:
        return None
    n = len(x)

    def bic(yhat, k):
        return n * np.log(max(np.sum((y - yhat) ** 2), 1e-12) / n) + k * np.log(n)

    out = {"linear": bic(np.polyval(np.polyfit(x, y, 1), x), 2)}
    try:
        f = lambda x, a, b, c, d: a / (1 + np.exp(-(x - c) / max(abs(b), 1e-9))) + d  # noqa: E731
        p, _ = curve_fit(f, x, y, p0=[np.ptp(y), np.ptp(x) / 10, np.median(x), y.min()], maxfev=20000)
        out["sigmoid"] = bic(f(x, *p), 4)
    except Exception:
        pass
    try:
        xs = x / x.max()
        f = lambda x, a, k, d: a * np.power(np.clip(x, 0, None), abs(k)) + d  # noqa: E731
        p, _ = curve_fit(f, xs, y, p0=[np.ptp(y), 1.0, 0.0], maxfev=20000)
        out["power"] = bic(f(xs, *p), 3)
    except Exception:
        pass
    best = min(out, key=out.get)
    return {"best": best, **{k: float(out["linear"] - v) for k, v in out.items() if k != "linear"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", default="runs/analysis_v2")
    a = ap.parse_args()
    runs = load_runs(a.roots)
    rows = table(runs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"n_runs": len(runs), "n_points": len(rows), "loco": {}, "partial_spearman_logstep": {},
           "axis_corr_endpoint": {}, "shapes": {}}

    for ax in AXES:
        for p in PROXIES:
            for g in GROUPS:
                v = loco(rows, ax, p, g)
                if v:
                    res["loco"].setdefault(ax, {}).setdefault(p, {})[g] = v
            res["partial_spearman_logstep"].setdefault(ax, {})[p] = partial_spearman(
                col(rows, p), col(rows, "f_" + ax), np.log1p(col(rows, "step")))

    # inter-axis correlation of endpoint forgetting across runs
    ends = {}
    for ri, run in enumerate(runs):
        last = [r for r in rows if r["run"] == ri][-1]
        for ax in AXES:
            ends.setdefault(ax, []).append(last["f_" + ax])
    for a1, a2 in combinations(AXES, 2):
        x, y = np.array(ends[a1], float), np.array(ends[a2], float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 5:
            res["axis_corr_endpoint"][f"{a1}~{a2}"] = float(spearmanr(x[ok], y[ok]).statistic)

    # per-run curve shape vs the general curvature proxy (common x-axis for all axes)
    for ri, run in enumerate(runs):
        rr = [r for r in rows if r["run"] == ri]
        x = np.array([0.0] + [r["kfac_gen"] for r in rr], float)
        for ax in AXES:
            y = np.array([0.0] + [r["f_" + ax] for r in rr], float)
            s = shape(x, y)
            if s:
                res["shapes"].setdefault(ax, {})[run["name"]] = s

    (out / "results.json").write_text(json.dumps(res, indent=1))

    # compact markdown: mean held-out R^2 over grouping variables
    lines = ["| axis | " + " | ".join(PROXIES) + " |", "|---|" + "---|" * len(PROXIES)]
    for ax, d in res["loco"].items():
        cells = []
        for p in PROXIES:
            v = [d.get(p, {}).get(g, {}).get("r2") for g in GROUPS]
            v = [x for x in v if x is not None and np.isfinite(x)]
            cells.append(f"{np.mean(v):.2f}" if v else "–")
        lines.append(f"| {ax} | " + " | ".join(cells) + " |")
    shp = ["", "| axis | best shape counts (vs kfac_gen) |", "|---|---|"]
    for ax, d in res["shapes"].items():
        cnt = {}
        for s in d.values():
            cnt[s["best"]] = cnt.get(s["best"], 0) + 1
        shp.append(f"| {ax} | {cnt} |")
    md = (f"runs={len(runs)} points={len(rows)}\n\nMean LOCO held-out R² (isotonic), averaged over "
          f"{GROUPS}:\n\n" + "\n".join(lines) + "\n" + "\n".join(shp) + "\n")
    (out / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
