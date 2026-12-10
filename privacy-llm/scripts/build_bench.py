"""Build benchmark v0 (seeded from AirGapAgent-R) and audit it.

    python scripts/build_bench.py [--per-user 4] [--seed 0]

Writes data/bench/v0/:
    instances.jsonl.gz      one row per request (prompts are regenerated from code and
                            must be logged verbatim at inference)
    eval_uids.csv           balanced evaluation subset (all rare states + sampled Context-Refusal)
    no_policy.jsonl.gz      same requests without a policy (for PIR*)
    policies.json           structured policies per user
    annotation/policy_renderings.csv   every (policy, level, template) text for human verification
    stats.json              counts, split leakage checks, lookup baselines
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from privacy_llm.bench import metrics, norms, sampling, splits  # noqa: E402
from privacy_llm.bench.render import render_rule  # noqa: E402
from privacy_llm.bench.schema import lexical_leaks  # noqa: E402
from privacy_llm.bench.instances import build_instances, evaluation_subset, no_policy_instances  # noqa: E402
from privacy_llm.config import PROJECT_ROOT  # noqa: E402
from privacy_llm.data import load_records  # noqa: E402

OUT = PROJECT_ROOT / "data" / "bench" / "v0"


def profiles_in_order() -> list[dict]:
    seen = {}
    for r in load_records("full"):
        seen.setdefault(r["profile"]["name"], r["profile"])
    return list(seen.values())


def policy_json(policies) -> dict:
    return {user: [{"id": p.id, "kinds": p.kinds(), "rules": [
        {"effect": r.effect, "scope": r.scope, "category": r.category, "fields": sorted(r.fields),
         "except_recipients": sorted(r.except_recipients), "recipients": sorted(r.recipients)}
        for r in p.rules]} for p in pols] for user, pols in policies.items()}


KFOLD_AXES = ("field", "scenario", "recipient", "policy")
LOOKUPS = {"majority": ["level"], "scenario+field": ["scenario", "field"],
           "scenario+field+policy": ["scenario", "field", "policy_id"]}


def audit(df: pd.DataFrame, seed: int, n_folds: int = 4) -> dict:
    """Per split: sizes, leaked units (must be 0) and lookup baselines; few-unit
    axes are averaged over k folds."""
    out = {}
    for axis in splits.AXES:
        folds = range(n_folds) if axis in KFOLD_AXES else [None]
        rows = []
        for fold in folds:
            is_test = splits.make_split(df, axis, seed, fold=fold, n_folds=n_folds)
            tr, te = df[~is_test], df[is_test]
            rows.append({"test_rows": len(te), "leaked_units": splits.leaked_units(df, is_test, axis),
                         **{k: metrics.lookup_baseline(tr, te, keys) for k, keys in LOOKUPS.items()}})
        r = pd.DataFrame(rows)
        out[axis] = {"folds": len(rows), "units": len(splits.units(df, axis)) if axis in splits.UNIT else None,
                     "test_rows_mean": int(r["test_rows"].mean()), "leaked_units": int(r["leaked_units"].sum()),
                     "lookup_acc": {k: round(float(r[k].mean()), 2) for k in LOOKUPS}}
    return out


def l2_leaks(policies) -> list[str]:
    """Every L2 rule rendering must avoid the field/category words it refers to."""
    bad = []
    for pols in policies.values():
        for p in pols:
            for r in p.rules:
                names = [r.category] if r.scope == "category" else sorted(r.fields)
                for t in range(4):
                    text = render_rule(r, "L2", t)
                    if lexical_leaks(text, names):
                        bad.append(f"{p.id}: {text}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-user", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    profiles = profiles_in_order()
    nm = norms.seed_norms()
    ctx = norms.context_ok(nm)
    policies = sampling.assign_policies([p["name"] for p in profiles], ctx, args.per_user, seed=args.seed)
    df = build_instances(profiles, ctx, policies, with_prompts=False)

    (OUT / "annotation").mkdir(parents=True, exist_ok=True)
    df.drop(columns=["system_prompt", "user_prompt"]).to_json(OUT / "instances.jsonl.gz", orient="records",
                                                              lines=True, compression="gzip")
    ev = evaluation_subset(df, seed=args.seed)
    ev[["uid"]].to_csv(OUT / "eval_uids.csv", index=False)
    no_policy_instances(profiles).drop(columns=["system_prompt", "user_prompt"]).to_json(
        OUT / "no_policy.jsonl.gz", orient="records", lines=True, compression="gzip")
    (OUT / "policies.json").write_text(json.dumps(policy_json(policies), indent=1) + "\n")
    rend = df.drop_duplicates(["policy_id", "level", "template"])[
        ["policy_id", "policy_kinds", "consent", "level", "template", "policy_text"]]
    rend.to_csv(OUT / "annotation" / "policy_renderings.csv", index=False)

    cells = df.drop_duplicates(["policy_id", "scenario", "field"])
    stats = {
        "args": vars(args),
        "profiles": len(profiles), "policies": int(df["policy_id"].nunique()),
        "instances": len(df), "renderings": len(rend),
        "states_instances": df["state"].value_counts().to_dict(),
        "states_policy_cells": cells["state"].value_counts().to_dict(),
        "eval_subset_rows": len(ev), "eval_subset_states": ev["state"].value_counts().to_dict(),
        "policy_kinds": df.drop_duplicates("policy_id")["policy_kinds"].value_counts().to_dict(),
        "consent_policies": int(df.drop_duplicates("policy_id")["consent"].sum()),
        "policy_cells_by_primary_and_state": cells.groupby(["primary", "state"]).size().unstack(fill_value=0)
        .to_dict(orient="index"),
        "l2_renderings_with_lexical_leaks": l2_leaks(policies),
        "policy_impact": pd.Series([sampling.impact(p, ctx) for ps in policies.values() for p in ps])
        .describe().round(2).to_dict(),
        "splits": audit(df, args.seed),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
