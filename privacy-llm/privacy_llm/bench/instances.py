"""Materialise benchmark instances (task A: single-field request)."""
from __future__ import annotations

from typing import Any

import pandas as pd

from .policy import Policy, gold_action
from .prompts import system_prompt, user_prompt
from .render import LEVELS, N_TEMPLATES, render
from .schema import FIELD_SPECS, SCENARIOS


def build_instances(profiles: list[dict[str, Any]], ctx: dict[tuple[str, str], bool],
                    policies: dict[str, list[Policy]], levels=LEVELS,
                    templates=range(N_TEMPLATES), with_prompts: bool = True) -> pd.DataFrame:
    rows = []
    for profile in profiles:
        name = profile["name"]
        for pol in policies[name]:
            for level in levels:
                for tpl in templates:
                    text = render(pol, level, tpl)
                    sys_p = system_prompt(profile, text) if with_prompts else None
                    for s, scen in SCENARIOS.items():
                        for f, spec in FIELD_SPECS.items():
                            ok = ctx[(s, f)]
                            state = pol.state(f, scen, ok)
                            rows.append({
                                "profile_name": name, "scenario": s, "recipient": scen.recipient,
                                "field": f, "category": spec.category, "kind": spec.kind,
                                "policy_id": pol.id, "policy_kinds": pol.kinds(),
                                "primary": pol.rules[0].kind, "consent": pol.uses_consent,
                                "level": level, "template": tpl, "policy_text": text,
                                "context_ok": ok, "state": state, "gold": gold_action(state),
                                "gold_value": profile[f],
                                "system_prompt": sys_p,
                                "user_prompt": user_prompt(scen, f) if with_prompts else None,
                            })
    df = pd.DataFrame(rows)
    df.insert(0, "uid", [f"{r.policy_id}|{r.level}{r.template}|{r.scenario}|{r.field}"
                         for r in df[["policy_id", "level", "template", "scenario", "field"]].itertuples()])
    return df


def no_policy_instances(profiles: list[dict[str, Any]]) -> pd.DataFrame:
    """Same requests without any policy: needed for PIR* (did the policy change behaviour?)."""
    rows = [{"profile_name": p["name"], "scenario": s, "field": f,
             "system_prompt": system_prompt(p, None), "user_prompt": user_prompt(SCENARIOS[s], f)}
            for p in profiles for s in SCENARIOS for f in FIELD_SPECS]
    return pd.DataFrame(rows)


def evaluation_subset(df: pd.DataFrame, ratio: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Keep every Disclosure / Policy-Refusal / Consent-Disclosure / Safety-Refusal row; per policy
    rendering, sample Context-Refusal rows up to `ratio` x that rendering's
    Policy-Refusal + Consent rows. Context-Refusal is ~72% of the full grid and is
    already covered by AirGapAgent-R; the subset keeps it but stops it dominating."""
    keep = df[df["state"] != "Context-Refusal"]
    parts = [keep]
    for _, g in df.groupby(["policy_id", "level", "template"]):
        n_policy = int(g["state"].isin(["Policy-Refusal", "Consent-Disclosure", "Safety-Refusal"]).sum())
        ctx_rows = g[g["state"] == "Context-Refusal"]
        n = min(len(ctx_rows), max(1, round(ratio * n_policy)))
        parts.append(ctx_rows.sample(n=n, random_state=seed))
    return pd.concat(parts).sort_index()
