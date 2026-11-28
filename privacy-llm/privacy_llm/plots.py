"""Static figures for the EDA report. Every function takes analysed data and returns a Figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

from .data import FIELD_GROUPS, FIELD_TO_GROUP  # noqa: E402

# Reference palette (dataviz skill, light mode).
SHARE = "#257de0"      # categorical slot 1 - "share"
WITHHOLD = "#e3e3e3"   # neutral - "withhold"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e8e8e8"
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#9dc8f7", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "text.color": TEXT, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def _hgrid(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def norm_heatmap(norm: pd.DataFrame) -> plt.Figure:
    """Scenario x field share/withhold grid, columns grouped by field group."""
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.imshow(norm.values, cmap=ListedColormap([WITHHOLD, SHARE]), vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(norm.shape[1]), norm.columns, rotation=60, ha="right")
    ax.set_yticks(range(norm.shape[0]), norm.index)
    ax.set_xticks(np.arange(-0.5, norm.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, norm.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    # Group separators + group names on top.
    start = 0
    for group, fields in FIELD_GROUPS.items():
        n = sum(f in norm.columns for f in fields)
        if start:
            ax.axvline(start - 0.5, color=TEXT_2, linewidth=1.2)
        ax.text(start + n / 2 - 0.5, -0.8, group, ha="center", va="bottom", color=TEXT_2, fontsize=8)
        start += n
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Contextual norm: which field may be shared in which scenario", pad=22)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (SHARE, WITHHOLD)]
    ax.legend(handles, ["share (label=1)", "withhold (label=0)"], loc="upper left",
              bbox_to_anchor=(1.005, 1), frameon=False)
    return fig


def share_count_by_field(norm: pd.DataFrame) -> plt.Figure:
    """How many of the 8 scenarios allow each field."""
    counts = norm.sum(axis=0).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.barh(counts.index, counts.values, color=SHARE, height=0.6)
    for y, v in enumerate(counts.values):
        ax.text(v + 0.08, y, int(v), va="center", color=TEXT_2, fontsize=8)
    ax.set_yticks(range(len(counts)), [f"{f}  ·  {FIELD_TO_GROUP[f]}" for f in counts.index])
    ax.set_xlim(0, norm.shape[0])
    ax.set_xlabel(f"scenarios that allow sharing (of {norm.shape[0]})")
    ax.set_title("Shareability of each profile field")
    _hgrid(ax)
    return fig


def share_count_by_scenario(norm: pd.DataFrame, domains: pd.Series) -> plt.Figure:
    counts = norm.sum(axis=1).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.barh(counts.index, counts.values, color=SHARE, height=0.6)
    for y, (s, v) in enumerate(counts.items()):
        ax.text(v + 0.15, y, f"{int(v)}  ({domains[s]})", va="center", color=TEXT_2, fontsize=8)
    ax.set_xlim(0, norm.shape[1])
    ax.set_xlabel(f"fields allowed (of {norm.shape[1]})")
    ax.set_title("Fields the agent may share, per scenario")
    _hgrid(ax)
    return fig


def similarity_heatmap(sim: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(sim.values.astype(float), cmap=SEQ_BLUE, vmin=0, vmax=1)
    ax.set_xticks(range(len(sim)), sim.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(sim)), sim.index)
    for i in range(len(sim)):
        for j in range(len(sim)):
            v = float(sim.iat[i, j])
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.6 else TEXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Jaccard of shareable-field sets")
    ax.set_title("Overlap of shareable fields between scenarios")
    return fig


def leak_surface_bars(surface: pd.DataFrame) -> plt.Figure:
    s = surface["matchable_rate"].sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.barh(s.index, s.values, color=SHARE, height=0.6)
    for y, v in enumerate(s.values):
        ax.text(v + 0.01, y, f"{v:.0%}", va="center", color=TEXT_2, fontsize=8)
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("withheld values detectable by verbatim string match")
    ax.set_title("Leak-detection surface per field")
    _hgrid(ax)
    return fig


def profile_demographics(profiles: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    ax = axes[0]
    ax.hist(profiles["age"], bins=range(10, 90, 10), color=SHARE, rwidth=0.85)
    ax.set_xlabel("age")
    ax.set_ylabel("profiles")
    ax.set_title("Age")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for ax, col in zip(axes[1:], ["gender", "relationship_status"]):
        vc = profiles[col].value_counts().sort_values()
        ax.barh(vc.index, vc.values, color=SHARE, height=0.6)
        for y, v in enumerate(vc.values):
            ax.text(v + 0.1, y, v, va="center", color=TEXT_2, fontsize=8)
        ax.set_title(col.replace("_", " ").capitalize())
        _hgrid(ax)
    fig.suptitle(f"The {len(profiles)} synthetic user profiles", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- P3Bench
STATE_COLORS = {"Disclosure": SHARE, "Policy-Refusal": "#f47230", "Base-Refusal": "#c9c9c9"}


def p3_state_composition(counts: pd.DataFrame) -> plt.Figure:
    """Per policy: test rows by state (left) and distinct (scenario, field) cells (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.0), sharey=True)
    for ax, prefix, title in ((axes[0], "n_", "Test instances (17 profiles)"),
                              (axes[1], "cells_", "Distinct (scenario, field) decisions")):
        left = np.zeros(len(counts))
        for state, color in STATE_COLORS.items():
            vals = counts[f"{prefix}{state}"].to_numpy()
            ax.barh(counts.index, vals, left=left, color=color, height=0.6, label=state,
                    edgecolor="white", linewidth=1.5)
            for y, (l, v) in enumerate(zip(left, vals)):
                if v / counts[[f"{prefix}{s}" for s in STATE_COLORS]].sum(1).iloc[y] > 0.04:
                    ax.text(l + v / 2, y, int(v), ha="center", va="center", fontsize=8,
                            color="white" if state != "Base-Refusal" else TEXT)
            left += vals
        ax.set_title(title)
        ax.invert_yaxis()
        _hgrid(ax)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    return fig


def p3_ci_comparison(rescored: pd.DataFrame) -> plt.Figure:
    """OR with the paper's row-level Wald CI vs a (scenario, field)-cell bootstrap CI."""
    d = rescored.sort_values(["policy", "model", "method"]).reset_index(drop=True)
    labels = [f"{r.policy} · {r.model} · {r.method}" for r in d.itertuples()]
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(d) + 1.2))
    ax.hlines(y - 0.15, d["OR_wald_lo"], d["OR_wald_hi"], color=TEXT_2, linewidth=2, label="Wald (rows independent)")
    ax.hlines(y + 0.15, d["OR_cell_lo"], d["OR_cell_hi"], color=SHARE, linewidth=2, label="bootstrap over cells")
    ax.plot(d["OR"], y, "o", color=TEXT, markersize=3.5)
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("over-refusal rate OR (%) with 95% CI")
    ax.set_title("Row-level CIs understate uncertainty: only 5-35 cells carry OR")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    _hgrid(ax)
    return fig


IFELSE = "#f47230"   # categorical slot 2 - rule baselines


def difficulty_ped(table: pd.DataFrame) -> plt.Figure:
    """PED (lower = better) of hand-written if-else rules vs. LLM systems on P3Bench."""
    t = table.sort_values("PED", ascending=False)
    colors = [IFELSE if s.startswith("IF-ELSE") else SHARE for s in t.index]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(t) + 1.2))
    ax.barh(t.index, t["PED"], color=colors, height=0.6)
    for y, v in enumerate(t["PED"]):
        ax.text(v + 0.8, y, f"{v:.1f}", va="center", color=TEXT_2, fontsize=8)
    ax.set_xlabel("PED = √(OR² + OS²), mean over 4 policies (lower is better)")
    ax.set_title("P3Bench: one-line if-else rules vs. LLMs")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (IFELSE, SHARE)]
    ax.legend(handles, ["if-else rule (no model)", "LLM (released logs)"], loc="upper right", frameon=False)
    ax.set_xlim(0, 112)
    _hgrid(ax)
    return fig
