"""Held-out splits (docs/BENCH_SPEC.md §3). Each returns a boolean `is_test` Series."""
from __future__ import annotations

import random

import pandas as pd

AXES = ("iid", "profile", "cell", "field", "scenario", "phrasing")
UNIT = {  # what must never appear on both sides
    "profile": ["profile_name"], "cell": ["scenario", "field"], "field": ["field"],
    "scenario": ["scenario"], "phrasing": ["template"],
}


def _hold_out(df: pd.DataFrame, cols: list[str], frac: float, rng: random.Random) -> pd.Series:
    units = sorted(df[cols].drop_duplicates().itertuples(index=False, name=None))
    k = max(1, round(frac * len(units)))
    held = set(rng.sample(units, k))
    return pd.Series([u in held for u in df[cols].itertuples(index=False, name=None)], index=df.index)


def make_split(df: pd.DataFrame, axis: str, seed: int = 0, frac: float = 0.25) -> pd.Series:
    rng = random.Random(f"{axis}-{seed}")
    if axis == "iid":
        return pd.Series([rng.random() < frac for _ in range(len(df))], index=df.index)
    if axis == "phrasing":
        return df["template"] == df["template"].max()
    return _hold_out(df, UNIT[axis], frac, rng)


def leaked_units(df: pd.DataFrame, is_test: pd.Series, axis: str) -> int:
    """Units present in both train and test (must be 0 for every non-iid axis)."""
    if axis == "iid":
        return 0
    cols = UNIT[axis]
    tr = set(df.loc[~is_test, cols].itertuples(index=False, name=None))
    te = set(df.loc[is_test, cols].itertuples(index=False, name=None))
    return len(tr & te)
