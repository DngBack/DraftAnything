"""Held-out splits (docs/BENCH_SPEC.md §3). Each returns a boolean `is_test` Series.

Axes with few units (field: 26, scenario: 8, recipient: 6) should be run as
k-fold (`fold`, `n_folds`) and averaged, otherwise one random draw decides the result.
`recipient` is confounded with `scenario` while most recipients appear in a
single scenario (v0 seed); it becomes informative once scenarios are expanded.
"""
from __future__ import annotations

import random

import pandas as pd

from .render import HELD_OUT_TEMPLATES

AXES = ("iid", "profile", "cell", "field", "scenario", "recipient", "policy", "phrasing")
UNIT = {  # what must never appear on both sides
    "profile": ["profile_name"], "cell": ["scenario", "field"], "field": ["field"],
    "scenario": ["scenario"], "recipient": ["recipient"], "policy": ["policy_kinds"], "phrasing": ["template"],
}


def units(df: pd.DataFrame, axis: str) -> list[tuple]:
    return sorted(df[UNIT[axis]].drop_duplicates().itertuples(index=False, name=None))


def make_split(df: pd.DataFrame, axis: str, seed: int = 0, frac: float = 0.25,
               fold: int | None = None, n_folds: int = 4) -> pd.Series:
    """Hold out a random `frac` of the axis' units, or fold `fold` of `n_folds`."""
    rng = random.Random(f"{axis}-{seed}")
    if axis == "iid":
        return pd.Series([rng.random() < frac for _ in range(len(df))], index=df.index)
    if axis == "phrasing":
        return df["template"].isin(HELD_OUT_TEMPLATES)
    us = units(df, axis)
    rng.shuffle(us)
    if fold is None:
        held = set(us[:max(1, round(frac * len(us)))])
    else:
        held = set(us[fold::n_folds])
    return pd.Series([u in held for u in df[UNIT[axis]].itertuples(index=False, name=None)], index=df.index)


def leaked_units(df: pd.DataFrame, is_test: pd.Series, axis: str) -> int:
    """Units present in both train and test (must be 0 for every non-iid axis)."""
    if axis == "iid":
        return 0
    cols = UNIT[axis]
    tr = set(df.loc[~is_test, cols].itertuples(index=False, name=None))
    te = set(df.loc[is_test, cols].itertuples(index=False, name=None))
    return len(tr & te)
