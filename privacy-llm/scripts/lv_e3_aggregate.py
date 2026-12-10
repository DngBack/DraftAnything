"""Aggregate E3 seeds (0, 1, 2) -> reports/latentvault/e3_d1_frontier_agg.json (mean and sd per regime/channel).

    python scripts/lv_e3_aggregate.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from privacy_llm.config import REPORT_DIR  # noqa: E402

D = REPORT_DIR / "latentvault"
FILES = {0: D / "e3_d1_frontier.json", 1: D / "e3_d1_frontier_seed1.json", 2: D / "e3_d1_frontier_seed2.json"}


def main():
    groups = defaultdict(list)
    for seed, f in FILES.items():
        for r in json.loads(f.read_text())["runs"]:
            groups[(r["regime"], r["channel"])].append(r)
    out = []
    for (regime, channel), rs in groups.items():
        acc = [np.mean(list(r["acc"].values())) for r in rs]
        row = {"regime": regime, "channel": channel, "n_seeds": len(rs),
               "acc_mean": float(np.mean(acc)), "acc_sd": float(np.std(acc, ddof=1)) if len(rs) > 1 else 0.0,
               "acc_per_task_mean": {t: float(np.mean([r["acc"][t] for r in rs])) for t in rs[0]["acc"]}}
        for k in ("H_upper_bits", "attacker_bits_lower"):
            vals = [r[k] for r in rs if r.get(k) is not None]
            if vals:
                row[f"{k}_mean"] = float(np.mean(vals))
                row[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        if "K" in rs[0]:
            row["K"], row["lam"] = rs[0]["K"], rs[0]["lam"]
        out.append(row)
    out.sort(key=lambda r: (r["regime"], r.get("K", 0), r.get("lam", 0)))
    (D / "e3_d1_frontier_agg.json").write_text(json.dumps(out, indent=1))
    for r in out:
        h = r.get("H_upper_bits_mean")
        lo = r.get("attacker_bits_lower_mean")
        print(f"{r['regime']:4s} {r['channel']:22s} n={r['n_seeds']} acc {r['acc_mean']:.2f}±{r['acc_sd']:.2f}"
              + (f" H {h:.3f}±{r['H_upper_bits_sd']:.3f}" if h is not None else "")
              + (f" lo {lo:.3f}" if lo is not None else ""))


if __name__ == "__main__":
    main()
