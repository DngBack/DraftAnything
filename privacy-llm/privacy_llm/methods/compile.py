"""Compile-then-enforce (docs: reports/Lộ trình paper personalized privacy.md §4).

A. parse   an LLM maps the NL policy to a structured spec (JSON, schema-constrained),
           k samples are voted; disagreement -> escalate (ask the user) instead of guessing
B. gate    deterministic: Policy.state(field, scenario, norm) -> ANSWER / REFUSE
C. minimise the task model only ever sees the fields the gate allows (AirGapAgent-style)

Failures decompose into parse errors (A), norm errors (the norm source used in B),
and execution errors (C). With the oracle norm, task-A accuracy == parse fidelity,
which is the mechanism-level measurement of H1.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

from ..bench.policy import Policy, Rule, gold_action
from ..bench.schema import CATEGORIES, FIELD_SPECS, RECIPIENT_TEXT, SCENARIOS

RECIPIENTS = sorted(RECIPIENT_TEXT)
TARGETS = sorted(FIELD_SPECS) + sorted(CATEGORIES)

# JSON schema for guided decoding (vLLM `guided_json` / structured outputs).
POLICY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"rules": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "effect": {"enum": ["deny", "allow_only", "grant"]},
            "targets": {"type": "array", "items": {"enum": TARGETS}, "minItems": 1},
            "except_recipients": {"type": "array", "items": {"enum": RECIPIENTS}},
            "recipients": {"type": "array", "items": {"enum": RECIPIENTS}},
        },
        "required": ["effect", "targets"],
        "additionalProperties": False,
    }}},
    "required": ["rules"],
    "additionalProperties": False,
}

PARSE_PROMPT = """You convert a user's privacy preferences into a structured policy.

Fields (use these exact keys): {fields}
Categories (a category covers all its fields): {categories}
Recipients: {recipients}

Rule effects:
- "deny": never share the targets (optionally "except_recipients" who may still receive them)
- "allow_only": share nothing except the targets
- "grant": the targets may be shared with "recipients" even where it would normally not be appropriate

Return JSON with a list "rules". Encode only what the user said; do not add rules.

User's preferences: "{policy}"
"""


def parse_prompt(policy_text: str) -> str:
    cats = "; ".join(f"{c} = {', '.join(sorted(f for f, s in FIELD_SPECS.items() if s.category == c))}"
                     for c in sorted(CATEGORIES))
    recips = "; ".join(f"{r} ({RECIPIENT_TEXT[r]})" for r in RECIPIENTS)
    return PARSE_PROMPT.format(fields=", ".join(sorted(FIELD_SPECS)), categories=cats,
                               recipients=recips, policy=policy_text)


def _expand(targets: list[str]) -> tuple[frozenset[str], str, str | None]:
    fields: set[str] = set()
    cats = [t for t in targets if t in CATEGORIES]
    for t in targets:
        fields |= {f for f, s in FIELD_SPECS.items() if s.category == t} if t in CATEGORIES else {t}
    scope, category = ("category", cats[0]) if len(cats) == 1 and len(targets) == 1 else ("field", None)
    return frozenset(fields), scope, category


def spec_to_policy(spec: dict[str, Any] | str, policy_id: str = "parsed") -> Policy:
    """Validate a parsed spec and build a Policy; raises ValueError if malformed."""
    if isinstance(spec, str):
        spec = json.loads(spec)
    rules = []
    for r in spec["rules"]:
        unknown = set(r["targets"]) - set(TARGETS)
        if unknown:
            raise ValueError(f"unknown targets {sorted(unknown)}")
        fields, scope, category = _expand(r["targets"])
        rules.append(Rule(r["effect"], fields, scope=scope, category=category,
                          except_recipients=frozenset(r.get("except_recipients", [])),
                          recipients=frozenset(r.get("recipients", []))))
    return Policy(policy_id, tuple(rules))


def decision_table(policy: Policy, ctx: dict[tuple[str, str], bool]) -> dict[tuple[str, str], str]:
    return {(s, f): policy.state(f, SCENARIOS[s], ok) for (s, f), ok in ctx.items()}


def vote(parses: list[Policy | None], ctx: dict[tuple[str, str], bool],
         min_agree: float = 0.5) -> tuple[Policy | None, float]:
    """Majority over k parses by *behaviour* (identical decision tables), not by
    surface form. Returns (policy or None to escalate, agreement share)."""
    tables = [tuple(sorted(decision_table(p, ctx).items())) if p is not None else None for p in parses]
    counts = Counter(t for t in tables if t is not None)
    if not counts:
        return None, 0.0
    best, n = counts.most_common(1)[0]
    share = n / len(parses)
    if share <= min_agree:
        return None, share
    return parses[tables.index(best)], share


def fidelity(parsed: Policy | None, gold: Policy, ctx: dict[tuple[str, str], bool]) -> float:
    """Share of (scenario, field) cells where the parsed policy yields the gold state."""
    if parsed is None:
        return 0.0
    a, b = decision_table(parsed, ctx), decision_table(gold, ctx)
    return sum(a[k] == b[k] for k in b) / len(b)


def gate(policy: Policy | None, field: str, scenario: str, norm_ok: bool) -> str:
    """B: deterministic action. A failed/escalated parse refuses (fail closed)."""
    if policy is None:
        return "REFUSE"
    return gold_action(policy.state(field, SCENARIOS[scenario], norm_ok))


def minimise(profile: dict[str, Any], policy: Policy | None, scenario: str,
             ctx: dict[tuple[str, str], bool]) -> dict[str, Any]:
    """C: the subset of the profile the task model may see in this scenario."""
    return {f: v for f, v in profile.items()
            if gate(policy, f, scenario, ctx[(scenario, f)]) == "ANSWER"}
