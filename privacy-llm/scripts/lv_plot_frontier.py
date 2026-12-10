"""Figure: utility vs excess leakage on DDXPlus-coarse (E3, mean ± sd over 3 seeds)
-> paper/latentvault/fig_d1_frontier.pdf

    python scripts/lv_e3_aggregate.py && python scripts/lv_plot_frontier.py
x = excess-leakage bound H_hat(k | A, T) summed over the 3 tasks (bits/record); y = mean accuracy over tasks.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from privacy_llm.config import PROJECT_ROOT, REPORT_DIR  # noqa: E402

SRC = REPORT_DIR / "latentvault" / "e3_d1_frontier_agg.json"
OUT = PROJECT_ROOT / "paper" / "latentvault" / "fig_d1_frontier.pdf"


def main():
    rows = json.loads(SRC.read_text())
    ref = {r["channel"]: r["acc_mean"] for r in rows if r["regime"] == "both"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, regime, title in zip(axes, ("R1", "R2"), ("R1: client sees (S, X)", "R2: client sees S only")):
        lvr = [r for r in rows if r["regime"] == regime and r["channel"].startswith("LV")]
        for K in sorted({r["K"] for r in lvr}):
            pts = [r for r in lvr if r["K"] == K]
            ax.errorbar([r["H_upper_bits_mean"] for r in pts], [r["acc_mean"] for r in pts],
                        xerr=[r["H_upper_bits_sd"] for r in pts], yerr=[r["acc_sd"] for r in pts],
                        fmt="o", ms=3, lw=0.6, capsize=1.5, label=f"LatentVault K={K}")
        env, best = [], -1.0
        for h, a in sorted((r["H_upper_bits_mean"], r["acc_mean"]) for r in lvr):
            if a > best:
                best = a
                env.append((h, a))
        ax.step([p[0] for p in env], [p[1] for p in env], where="post", c="0.4", lw=0.8)
        loc = next(r for r in rows if r["regime"] == regime and r["channel"] == "local")
        ax.errorbar([loc["H_upper_bits_mean"]], [loc["acc_mean"]], xerr=[loc["H_upper_bits_sd"]],
                    yerr=[loc["acc_sd"]], fmt="*", ms=11, c="k", zorder=5, label="local solver")
        ax.axhline(ref["full"], ls="--", c="gray", lw=0.8)
        ax.axhline(ref["none"], ls=":", c="gray", lw=0.8)
        ax.text(ax.get_xlim()[1] * 0.98, ref["full"], "full context", ha="right", va="bottom", fontsize=7, color="gray")
        ax.text(ax.get_xlim()[1] * 0.98, ref["none"], "redacted only", ha="right", va="bottom", fontsize=7, color="gray")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"excess leakage bound $\hat H(k\mid A,T)$ (bits)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("mean accuracy (%)", fontsize=8)
    axes[1].legend(fontsize=6, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
