"""Figure 2: private-inference methods on the (utility, excess leakage) plane.

    python scripts/lv_plot_methods.py   -> paper/latentvault/fig_methods.pdf, reports/latentvault/methods_table.json
x = excess span recall@|S| of an attacker that sees the transmitted text and A, over an A-only attacker (E2b);
y = cloud MC1 (Llama-2-7B-chat, authors' prompt). One panel per (dataset, A). Local solver = client-side LR (E0):
it sends nothing private, so its excess leakage is 0 by construction (the cloud only sees the redacted query if
consulted at all; here it is not consulted).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from privacy_llm.config import PROJECT_ROOT, REPORT_DIR  # noqa: E402

RUN = PROJECT_ROOT / "runs" / "lv" / "e2b"
OUT = PROJECT_ROOT / "paper" / "latentvault" / "fig_methods.pdf"
PANELS = [("ddxplus", "answer", "Pri-DDXPlus, A = diagnosis"), ("ddxplus", "urg", "Pri-DDXPlus, A = urgency"),
          ("nlice", "answer", "Pri-NLICE, A = diagnosis"), ("slja", "answer", "Pri-SLJA, A = charge")]


def main():
    e0 = json.loads((REPORT_DIR / "latentvault" / "e0_local_solver.json").read_text())
    table, panels = {}, []
    for ds, task, title in PANELS:
        f = REPORT_DIR / "latentvault" / f"e2b_{ds}.json"
        if not f.exists():
            continue
        rep = json.loads(f.read_text())["tasks"][task]
        util_f = RUN / ds / "utility.json"
        util = json.loads(util_f.read_text())["methods"] if util_f.exists() else {}
        pts = {}
        for m, v in rep["methods"].items():
            mc1 = util.get(m, {}).get("mc1", v.get("mc1"))
            if mc1 is not None:
                pts[m] = (v["excess_recall"], mc1, v["bits_lower"])
        pts["local solver"] = (0.0, e0[ds]["local_mc1_full"][0], 0.0)
        table[f"{ds}/{task}"] = {"base_recall": rep["base_recall"], "points": pts}
        panels.append((title, pts))
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 2.8), sharey=False)
        axes = axes if len(panels) > 1 else [axes]
        for ax, (title, pts) in zip(axes, panels):
            for fam, mk in (("dx_all", "o-"), ("dx_span", "s-")):
                ms = sorted((k for k in pts if k.startswith(fam)), key=lambda k: float(k.split("@")[1]))
                if ms:
                    ax.plot([pts[k][0] for k in ms], [pts[k][1] for k in ms], mk, ms=3, lw=0.8,
                            label=r"$d_\chi$ " + ("all tokens" if fam == "dx_all" else "spans only"))
            if "full" in pts and "redact" in pts:  # trivial mixture: send the full query w.p. p, else the redacted one
                ax.plot([pts["redact"][0], pts["full"][0]], [pts["redact"][1], pts["full"][1]], ":", c="0.5", lw=0.9,
                        label="mixture full/redacted")
            for k, mk, c in (("full", "^", "C3"), ("redact", "v", "C4"), ("local solver", "*", "k")):
                if k in pts:
                    ax.scatter([pts[k][0]], [pts[k][1]], marker=mk, s=60 if k == "local solver" else 30, c=c,
                               zorder=5, label=k)
            ax.set_title(title, fontsize=8)
            ax.set_xlabel("excess span recall over A (points)", fontsize=7)
            ax.tick_params(labelsize=7)
        axes[0].set_ylabel("MC1 (%)", fontsize=8)
        axes[-1].legend(fontsize=6, loc="lower right")
        fig.tight_layout()
        fig.savefig(OUT)
        print(f"wrote {OUT}")
    for key, v in table.items():  # utility gain of each method over the full/redacted mixture at equal excess leakage
        pts = v["points"]
        if "full" not in pts or "redact" not in pts:
            continue
        (x0, y0, _), (x1, y1, _) = pts["redact"], pts["full"]
        v["gain_over_mixture"] = {}
        for m, (x, y, _) in pts.items():
            if m.startswith("dx") and x1 != x0:
                t = min(1.0, max(0.0, (x - x0) / (x1 - x0)))
                v["gain_over_mixture"][m] = round(y - (y0 + t * (y1 - y0)), 2)
    (REPORT_DIR / "latentvault" / "methods_table.json").write_text(json.dumps(table, indent=1))
    for k, v in table.items():
        print(k, "gain over mixture:", v.get("gain_over_mixture"))


if __name__ == "__main__":
    main()
