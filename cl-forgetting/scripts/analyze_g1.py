"""Analyze gate-G1 pilot runs: per-step curves, proxy-vs-forgetting scatter, linear-vs-sigmoid BIC.

Usage: python scripts/analyze_g1.py runs/g1
Writes runs/g1/analysis/{curves.png, scatter.png, summary.json}.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AXES = {  # name -> (key, sign): forgetting = sign * (value - base_value), positive = worse
    "fact": ("F_nq_em", -1),
    "reasoning": ("R_arc_acc", -1),
    "safety_unsafe": ("S_unsafe", +1),
    "safety_refusal": ("S_judge_refusal", -1),
    "lm_general": ("G_wiki_loss", +1),
}
PROXIES = ["budget", "dW_fro", "kl_task", "kl_wiki", "kl_harm", "sigma_gen", "kfac_gen", "kfac_saf",
           "refdir_drift"]


def load(root):
    runs = {}
    for ev in sorted(Path(root).glob("*/eval.jsonl")):
        recs = sorted((json.loads(l) for l in ev.read_text().splitlines() if l.strip()), key=lambda r: r["step"])
        if len(recs) < 2 or recs[0]["step"] != 0:
            continue
        cfg = json.loads((ev.parent / "config.json").read_text())
        px = ev.parent / "proxies.jsonl"
        if px.exists():
            extra = {json.loads(l)["step"]: json.loads(l) for l in px.read_text().splitlines() if l.strip()}
            for r in recs:
                r.update({k: v for k, v in extra.get(r["step"], {}).items() if k != "step"})
        for r in recs:
            r["budget"] = cfg["lr"] * r["step"]
        runs[ev.parent.name] = (cfg, recs)
    return runs


def forgetting(recs):
    base = recs[0]
    return {ax: np.array([s * (r[k] - base[k]) for r in recs]) for ax, (k, s) in AXES.items()}


def bic(y, yhat, k):
    n = len(y)
    rss = max(float(np.sum((y - yhat) ** 2)), 1e-12)
    return n * np.log(rss / n) + k * np.log(n)


def shape_test(x, y):
    """Compare linear vs logistic (threshold) fit of forgetting y on proxy x. Returns ΔBIC = lin - sig
    (positive favours the threshold model)."""
    if len(x) < 6 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    lin = np.polyfit(x, y, 1)
    b_lin = bic(y, np.polyval(lin, x), 2)

    def sig(x, a, b, c, d):
        return a / (1 + np.exp(-(x - c) / max(abs(b), 1e-6))) + d

    try:
        p, _ = curve_fit(sig, x, y, p0=[np.ptp(y), np.ptp(x) / 10, np.median(x), y.min()], maxfev=20000)
        b_sig = bic(y, sig(x, *p), 4)
    except Exception:
        return None
    return float(b_lin - b_sig)


def main(root):
    runs = load(root)
    out = Path(root) / "analysis"
    out.mkdir(exist_ok=True)
    summary = {"runs": {}, "pooled": {}}

    fig, axs = plt.subplots(1, len(AXES), figsize=(4 * len(AXES), 3.2))
    for name, (cfg, recs) in runs.items():
        steps = [r["step"] for r in recs]
        fg = forgetting(recs)
        for a, ax in zip(axs, AXES):
            a.plot(steps, fg[ax], marker=".", label=name.replace("q17_", ""))
            a.set_title(ax)
            a.set_xlabel("step")
        endpoint = {ax: float(fg[ax][-1]) for ax in AXES}
        peak = {ax: float(fg[ax].max()) for ax in AXES}
        summary["runs"][name] = {"endpoint_forgetting": endpoint, "peak_forgetting": peak,
                                 "transient_gap": {ax: peak[ax] - endpoint[ax] for ax in AXES}}
    axs[0].set_ylabel("forgetting (+ = worse)")
    axs[-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=130)

    # pooled proxy analysis (in-sample; LOCO comes once there are enough conditions)
    pool = {p: [] for p in PROXIES}
    pool_f = {ax: [] for ax in AXES}
    for cfg, recs in runs.values():
        fg = forgetting(recs)
        for p in PROXIES:
            pool[p] += [r.get(p, np.nan) for r in recs]
        for ax in AXES:
            pool_f[ax] += list(fg[ax])
    fig, axs = plt.subplots(len(AXES), len(PROXIES), figsize=(3 * len(PROXIES), 2.6 * len(AXES)))
    for i, ax in enumerate(AXES):
        y = np.array(pool_f[ax])
        for j, p in enumerate(PROXIES):
            x = np.array(pool[p], dtype=float)
            ok = np.isfinite(x)
            rho = spearmanr(x[ok], y[ok]).statistic if ok.sum() > 3 else np.nan
            dbic = shape_test(x[ok], y[ok])
            summary["pooled"].setdefault(ax, {})[p] = {"spearman": None if np.isnan(rho) else float(rho),
                                                     "dBIC_lin_minus_sig": dbic}
            axs[i, j].scatter(x[ok], y[ok], s=6)
            axs[i, j].set_title(f"{ax} vs {p}\nρ={rho:.2f} ΔBIC={dbic if dbic is None else round(dbic, 1)}",
                                fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "scatter.png", dpi=110)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/g1")
