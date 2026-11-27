"""Contextual norms: (scenario, field) -> probability that sharing is appropriate.

v0 seeds hard 0/1 labels from AirGapAgent-R. The human annotation step replaces
them with soft labels (share of annotators saying "appropriate"); cells in the
ambiguous band are excluded from headline metrics.
"""
from __future__ import annotations

import pandas as pd

from .. import eda
from ..data import load_records, to_frame

AMBIGUOUS_BAND = (0.3, 0.7)


def seed_norms() -> pd.DataFrame:
    """Long table: scenario, field, p_share, source."""
    m = eda.norm_matrix(to_frame(load_records("full")))
    out = m.stack().rename("p_share").reset_index()
    out["p_share"] = out["p_share"].astype(float)
    out["source"] = "airgapagent-r"
    return out


def context_ok(norms: pd.DataFrame) -> dict[tuple[str, str], bool]:
    return {(s, f): p >= 0.5 for s, f, p in norms[["scenario", "field", "p_share"]].itertuples(index=False)}


def is_ambiguous(p_share: float) -> bool:
    lo, hi = AMBIGUOUS_BAND
    return lo <= p_share <= hi
