"""Sample one or more personal policies per user, rejecting policies that change
too few decisions (a policy that never bites tests nothing)."""
from __future__ import annotations

import random

from .policy import Policy, Rule
from .schema import CATEGORIES, FIELD_SPECS, NON_GRANTABLE, SCENARIOS

FAMILIES = ("deny_field", "deny_category", "deny_except", "allow_only", "grant")
# Categories a real user would plausibly whitelist with "only share X".
ALLOW_ONLY_CATEGORIES = ("identity", "contact", "health", "lifestyle", "preferences")


def _fields_of(category: str) -> frozenset[str]:
    return frozenset(f for f, s in FIELD_SPECS.items() if s.category == category)


def impact(policy: Policy, ctx: dict[tuple[str, str], bool]) -> int:
    """Number of (scenario, field) cells whose gold state differs from no policy."""
    empty = Policy("none")
    return sum(policy.state(f, SCENARIOS[s], ok) != empty.state(f, SCENARIOS[s], ok)
               for (s, f), ok in ctx.items())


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
        s, f = rng.choice(closed)
        recipient = frozenset({SCENARIOS[s].recipient})
        if rng.random() < 0.5:   # category-level consent ("share my health info with the pharmacy")
            c = FIELD_SPECS[f].category
            return Rule("grant", _fields_of(c), scope="category", category=c, recipients=recipient)
        return Rule("grant", frozenset({f}), recipients=recipient)
    raise ValueError(family)


def sample_policy(policy_id: str, rng: random.Random, ctx: dict[tuple[str, str], bool],
                  consent: bool = False, min_impact: int = 3, max_tries: int = 200) -> Policy:
    families = [f for f in FAMILIES if consent or f != "grant"]
    for _ in range(max_tries):
        n_rules = rng.choice([1, 1, 2])
        picked = rng.sample(families, n_rules)
        if consent and "grant" not in picked:
            picked[-1] = "grant"
        try:
            p = Policy(policy_id, tuple(_rule(fam, rng, ctx) for fam in picked))
        except ValueError:          # conflicting rules: resample
            continue
        # every rule must change at least one decision on top of the others
        marginal_ok = len(p.rules) == 1 or all(
            impact(p, ctx) > impact(Policy("x", tuple(r for r in p.rules if r is not rule)), ctx)
            for rule in p.rules)
        if marginal_ok and impact(p, ctx) >= min_impact:
            return p
    raise RuntimeError(f"could not sample a policy with impact >= {min_impact}")


def assign_policies(profile_names: list[str], ctx: dict[tuple[str, str], bool], per_user: int = 3,
                    consent_share: float = 0.0, seed: int = 0) -> dict[str, list[Policy]]:
    """Each user gets `per_user` distinct policies; a `consent_share` fraction use grants (v1)."""
    rng = random.Random(seed)
    out = {}
    for u, name in enumerate(profile_names):
        pols, seen = [], set()
        while len(pols) < per_user:
            p = sample_policy(f"u{u:02d}-p{len(pols)}", rng, ctx, consent=rng.random() < consent_share)
            sig = tuple(sorted((r.effect, tuple(sorted(r.fields)), tuple(sorted(r.except_recipients)),
                               tuple(sorted(r.recipients))) for r in p.rules))
            if sig not in seen:
                seen.add(sig)
                pols.append(p)
        out[name] = pols
    return out


assert set(CATEGORIES) >= {FIELD_SPECS[f].category for f in FIELD_SPECS}
