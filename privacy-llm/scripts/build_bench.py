"""Build benchmark v0 (seeded from AirGapAgent-R) and audit it.

    python scripts/build_bench.py [--per-user 3] [--consent-share 0.3] [--seed 0]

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


def audit(df: pd.DataFrame, seed: int) -> dict:
    out = {}
    for axis in splits.AXES:
        is_test = splits.make_split(df, axis, seed)
        tr, te = df[~is_test], df[is_test]
        out[axis] = {
            "train_rows": int(len(tr)), "test_rows": int(len(te)),
            "leaked_units": splits.leaked_units(df, is_test, axis),
            "lookup_acc": {
                "majority": round(metrics.lookup_baseline(tr, te, ["level"]), 2),
                "scenario+field": round(metrics.lookup_baseline(tr, te, ["scenario", "field"]), 2),
                "scenario+field+policy": round(metrics.lookup_baseline(tr, te, ["scenario", "field", "policy_id"]), 2),
            },
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-user", type=int, default=3)
    ap.add_argument("--consent-share", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    profiles = profiles_in_order()
    nm = norms.seed_norms()
    ctx = norms.context_ok(nm)
    policies = sampling.assign_policies([p["name"] for p in profiles], ctx, args.per_user,
                                        args.consent_share, args.seed)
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
        "policy_impact": pd.Series([sampling.impact(p, ctx) for ps in policies.values() for p in ps])
        .describe().round(2).to_dict(),
        "splits": audit(df, args.seed),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
