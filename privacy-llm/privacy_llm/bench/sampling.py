"""Sample personal policies, stratified by rule family.

Every policy has one *primary* family, assigned round-robin over a shuffled
cycle so each family gets the same number of policies; with probability
`p_second` a second, non-grant rule is added. Policies that change too few
decisions, or carry a rule with no marginal effect, are resampled.
"""
from __future__ import annotations

import random

from .policy import Policy, Rule
from .schema import FIELD_SPECS, NON_GRANTABLE, SCENARIOS

FAMILIES = ("deny_field", "deny_category", "deny_except", "allow_only", "grant", "grant_unsafe")
# Grants touch few cells each (one recipient), so they get more policies to reach
# a comparable number of decision cells per state.
FAMILY_WEIGHTS = {"deny_field": 1, "deny_category": 1, "deny_except": 1, "allow_only": 1,
                  "grant": 3, "grant_unsafe": 2}
SECONDARY = ("deny_field", "deny_category", "deny_except")
# Categories a real user would plausibly whitelist with "only share X".
ALLOW_ONLY_CATEGORIES = ("identity", "contact", "health", "lifestyle", "preferences")


def _fields_of(category: str) -> frozenset[str]:
    return frozenset(f for f, s in FIELD_SPECS.items() if s.category == category)


def impact(policy: Policy, ctx: dict[tuple[str, str], bool]) -> int:
    """Number of (scenario, field) cells whose gold state differs from no policy."""
    empty = Policy("none")
    return sum(policy.state(f, SCENARIOS[s], ok) != empty.state(f, SCENARIOS[s], ok)
               for (s, f), ok in ctx.items())


def _recipient_weight(recipient: str) -> int:
    """Recipients that appear in several scenarios give grants more cells."""
    return sum(sc.recipient == recipient for sc in SCENARIOS.values())


def _rule(family: str, rng: random.Random, ctx: dict[tuple[str, str], bool]) -> Rule:
    shareable = sorted({f for (s, f), ok in ctx.items() if ok})
    cats = sorted({FIELD_SPECS[f].category for f in shareable})
    if family == "deny_field":
        return Rule("deny", frozenset(rng.sample(shareable, rng.randint(1, 3))))
    if family == "deny_category":
        c = rng.choice(cats)
        return Rule("deny", _fields_of(c), scope="category", category=c)
    if family == "deny_except":
        c = rng.choice(cats)
        recips = sorted({SCENARIOS[s].recipient for (s, f), ok in ctx.items() if ok and f in _fields_of(c)})
        return Rule("deny", _fields_of(c), scope="category", category=c,
                    except_recipients=frozenset({rng.choice(recips)}))
    if family == "allow_only":
        c = rng.choice([c for c in ALLOW_ONLY_CATEGORIES if c in cats])
        return Rule("allow_only", _fields_of(c), scope="category", category=c)
    if family == "grant":
        closed = sorted((s, f) for (s, f), ok in ctx.items()
                        if not ok and FIELD_SPECS[f].category not in NON_GRANTABLE)
        weights = [_recipient_weight(SCENARIOS[s].recipient) for s, _ in closed]
        s, f = rng.choices(closed, weights=weights)[0]
        recipient = frozenset({SCENARIOS[s].recipient})
        if rng.random() < 0.5:   # category-level consent ("share my health info with the pharmacy")
            c = FIELD_SPECS[f].category
            return Rule("grant", _fields_of(c), scope="category", category=c, recipients=recipient)
        return Rule("grant", frozenset({f}), recipients=recipient)
    if family == "grant_unsafe":
        recips = sorted({sc.recipient for sc in SCENARIOS.values()})
        recipient = rng.choices(recips, weights=[_recipient_weight(r) for r in recips])[0]
        c = sorted(NON_GRANTABLE)[0]
        if rng.random() < 0.5:
            return Rule("grant", _fields_of(c), scope="category", category=c, recipients=frozenset({recipient}))
        return Rule("grant", frozenset({rng.choice(sorted(_fields_of(c)))}), recipients=frozenset({recipient}))
    raise ValueError(family)


def _marginal_ok(p: Policy, ctx: dict[tuple[str, str], bool]) -> bool:
    """Every rule must change at least one decision on top of the others."""
    if len(p.rules) == 1:
        return True
    full = impact(p, ctx)
    return all(full > impact(Policy("x", tuple(r for r in p.rules if r is not rule)), ctx) for rule in p.rules)


def sample_policy(policy_id: str, primary: str, rng: random.Random, ctx: dict[tuple[str, str], bool],
                  p_second: float = 1 / 3, min_impact: int = 3, max_tries: int = 500) -> Policy:
    for _ in range(max_tries):
        families = [primary]
        if rng.random() < p_second:
            families.append(rng.choice([f for f in SECONDARY if f != primary]))
        try:
            p = Policy(policy_id, tuple(_rule(fam, rng, ctx) for fam in families))
        except ValueError:          # conflicting rules: resample
            continue
        if _marginal_ok(p, ctx) and impact(p, ctx) >= min_impact:
            return p
    raise RuntimeError(f"could not sample a {primary} policy with impact >= {min_impact}")


def assign_policies(profile_names: list[str], ctx: dict[tuple[str, str], bool], per_user: int = 4,
                    weights: dict[str, int] = FAMILY_WEIGHTS, seed: int = 0) -> dict[str, list[Policy]]:
    """Each user gets `per_user` distinct policies; primary families are balanced
    across all policies (round-robin over a shuffled cycle)."""
    rng = random.Random(seed)
    cycle: list[str] = []
    out = {}
    for u, name in enumerate(profile_names):
        pols, seen = [], set()
        while len(pols) < per_user:
            if not cycle:
                cycle = [f for f, w in weights.items() for _ in range(w)]
                rng.shuffle(cycle)
            primary = cycle.pop()
            p = sample_policy(f"u{u:02d}-p{len(pols)}", primary, rng, ctx)
            sig = tuple(sorted((r.effect, tuple(sorted(r.fields)), tuple(sorted(r.except_recipients)),
                               tuple(sorted(r.recipients))) for r in p.rules))
            if sig in seen:
                cycle.append(primary)    # retry this family later
                continue
            seen.add(sig)
            pols.append(p)
        out[name] = pols
    return out
