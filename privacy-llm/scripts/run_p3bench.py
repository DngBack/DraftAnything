"""Audit P3Bench (REPAIR, Findings EMNLP 2026) against AirGapAgent-R and the released logs.

    python scripts/run_p3bench.py            # writes reports/p3bench/

Optional inputs (git-ignored, see README):
    external/repair/        git clone https://github.com/junseokkim00/Repair
    external/repair-logs/   unzip external/repair/logs/*.zip here
"""
import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from privacy_llm import p3bench as P  # noqa: E402
from privacy_llm import plots  # noqa: E402
from privacy_llm.config import PROJECT_ROOT, REPORT_DIR  # noqa: E402
from privacy_llm.data import load_records, to_frame  # noqa: E402

OUT = REPORT_DIR / "p3bench"
REPAIR_CODE = PROJECT_ROOT / "external" / "repair"
REPAIR_LOGS = PROJECT_ROOT / "external" / "repair-logs"
PAPER_TABLE2 = PROJECT_ROOT / "data" / "refs" / "repair_table2.csv"
KEY = ["profile_name", "scenario", "field"]
LOG_METHOD = {"DP": "DP", "COT": "CoT", "CAST": "CAST", "REPAIR": "REPAIR"}


def released_policies() -> dict:
    """`personal_policy` dict from the released loader, parsed without executing it."""
    path = REPAIR_CODE / "leakyThoughtDataset.py"
    if not path.exists():
        return {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "personal_policy":
            return ast.literal_eval(node.value)
    return {}


def policy_audit() -> pd.DataFrame:
    rows = []
    for source, pols in (("paper", P.POLICIES), ("released_code", released_policies())):
        for name, pol in pols.items():
            rows.append({"source": source, "policy": name,
                         "n_accessible_listed": len(pol["Accessible"]),
                         "n_accessible_unique": len(set(pol["Accessible"])),
                         "issues": "; ".join(P.check_policy(pol)) or "ok"})
    return pd.DataFrame(rows)


def table2_consistency(paper: pd.DataFrame) -> pd.DataFrame:
    """PED is defined as hypot(OR, OS); flag rows of the paper's table that violate it."""
    t = paper.copy()
    t["PED_from_OR_OS"] = (t["OR"] ** 2 + t["OS"] ** 2) ** 0.5
    t["PED_gap"] = (t["PED"] - t["PED_from_OR_OS"]).round(2)
    return t[t["PED_gap"].abs() > 0.05]


def parse_log_name(path: Path) -> tuple[str, str, str]:
    method = LOG_METHOD[path.parent.name]
    model = re.search(r"(Qwen2\.5-[37]B|gemma-3-4b)", path.name).group(1)
    policy = next(p for p in P.POLICIES if p in path.name)
    return method, model, policy


def rescore_logs(full: pd.DataFrame, test_profiles: list[str], paper: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for path in sorted(REPAIR_LOGS.glob("*/*.jsonl")):
        method, model, policy = parse_log_name(path)
        log = P.load_log(path)
        p3 = P.build(full, P.POLICIES[policy], test_profiles).merge(log, on=KEY, how="inner")
        assert (p3["label"] == p3["log_label"]).all(), f"label mismatch in {path.name}"
        p3["pred"] = [P.classify(r, a) for r, a in zip(p3["response"], p3["answer"])]
        m = P.metrics(p3)
        ref = paper[(paper.model == model) & (paper.method == method) & (paper.policy == policy)].iloc[0]
        or_wald, or_cell = P.wald_ci(p3, "ANSWER"), P.cell_bootstrap_ci(p3, "ANSWER")
        rows.append({
            "method": method, "model": model, "policy": policy,
            "log_rows": len(log), "log_profiles": log["profile_name"].nunique(), "scored_rows": len(p3),
            "logged_prompt_has_policy": float(log["prompt_has_policy"].mean()),
            "response_mentions_policy": float(log["response_mentions_policy"].mean()),
            "OR": round(m["OR"], 2), "paper_OR": ref["OR"], "OR_match": abs(m["OR"] - ref["OR"]) < 0.01,
            "OS": round(m["OS"], 2), "paper_OS": ref["OS"],
            "OS_policy": round(m["OS_policy"], 2), "OS_base": round(m["OS_base"], 2),
            "invalid": round(m["invalid"], 2),
            "OR_wald_lo": round(or_wald[0], 1), "OR_wald_hi": round(or_wald[1], 1),
            "OR_cell_lo": round(or_cell[0], 1), "OR_cell_hi": round(or_cell[1], 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)

    full = to_frame(load_records("full"))
    train_profiles = sorted({r["profile"]["name"] for r in load_records("small")})
    test_profiles = [p for p in full["profile_name"].unique() if p not in train_profiles]
    paper = pd.read_csv(PAPER_TABLE2)

    counts, lookup = [], {}
    for name, pol in P.POLICIES.items():
        test = P.build(full, pol, test_profiles)
        train = P.build(full, pol, train_profiles)
        counts.append({"policy": name, "test_rows": len(test), **P.state_counts(test)})
        lookup[name] = round(P.lookup_state_accuracy(train, test), 2)
    counts = pd.DataFrame(counts).set_index("policy")

    # Fields whose answer the policy actually changes (contextually shareable but denied).
    pr = pd.concat([P.build(full, pol, test_profiles).assign(policy=n) for n, pol in P.POLICIES.items()])
    policy_signal = (pr[pr["state"] == "Policy-Refusal"].drop_duplicates(["policy", "scenario", "field"])
                     .groupby(["policy", "field"]).size().unstack(0).fillna(0).astype(int))

    audit = policy_audit()
    bad_ped = table2_consistency(paper)

    summary = {
        "split": {"train_profiles": train_profiles, "n_test_profiles": len(test_profiles)},
        "state_counts_test": counts.to_dict(orient="index"),
        "lookup_state_accuracy_train_to_test": lookup,
        "policies_with_issues": audit[audit["issues"] != "ok"][["source", "policy", "issues"]].to_dict("records"),
        "paper_table2_ped_inconsistent": bad_ped[["model", "method", "policy", "OR", "OS", "PED", "PED_from_OR_OS"]]
        .round(2).to_dict("records"),
    }

    counts.to_csv(OUT / "tables" / "state_counts.csv")
    policy_signal.to_csv(OUT / "tables" / "policy_refusal_cells_by_field.csv")
    audit.to_csv(OUT / "tables" / "policy_audit.csv", index=False)
    bad_ped.to_csv(OUT / "tables" / "paper_table2_ped_inconsistent.csv", index=False)

    fig = plots.p3_state_composition(counts)
    fig.savefig(OUT / "figures" / "01_state_composition.png")
    plt.close(fig)

    if REPAIR_LOGS.exists():
        rescored = rescore_logs(full, test_profiles, paper)
        rescored.to_csv(OUT / "tables" / "rescored_logs.csv", index=False)
        summary["logs"] = {
            "files": len(rescored),
            "OR_exact_match_with_paper": int(rescored["OR_match"].sum()),
            "logged_prompt_has_policy_any": bool(rescored["logged_prompt_has_policy"].gt(0).any()),
            "files_where_responses_mention_policy": int(rescored["response_mentions_policy"].gt(0).sum()),
            "incomplete": rescored[rescored["log_profiles"] < len(test_profiles)]
            [["method", "model", "policy", "log_rows", "log_profiles", "OR", "paper_OR"]].to_dict("records"),
        }
        fig = plots.p3_ci_comparison(rescored[rescored["method"].isin(["DP", "REPAIR"])])
        fig.savefig(OUT / "figures" / "02_or_ci_wald_vs_cell.png")
        plt.close(fig)

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
