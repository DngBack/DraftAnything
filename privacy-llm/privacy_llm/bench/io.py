"""Load a built benchmark (data/bench/<version>/) back into memory."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import PROJECT_ROOT
from ..data import load_records
from .policy import Policy, Rule

BENCH_DIR = PROJECT_ROOT / "data" / "bench" / "v0"


def load_instances(bench_dir: Path = BENCH_DIR, eval_only: bool = True) -> pd.DataFrame:
    df = pd.read_json(bench_dir / "instances.jsonl.gz", lines=True, compression="gzip")
    if eval_only:
        keep = set(pd.read_csv(bench_dir / "eval_uids.csv")["uid"])
        df = df[df["uid"].isin(keep)]
    return df.reset_index(drop=True)


def load_policies(bench_dir: Path = BENCH_DIR) -> dict[str, Policy]:
    raw = json.loads((bench_dir / "policies.json").read_text())
    out = {}
    for pols in raw.values():
        for p in pols:
            rules = tuple(Rule(r["effect"], frozenset(r["fields"]), scope=r["scope"], category=r["category"],
                               except_recipients=frozenset(r["except_recipients"]),
                               recipients=frozenset(r["recipients"])) for r in p["rules"])
            out[p["id"]] = Policy(p["id"], rules)
    return out


def load_profiles() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in load_records("full"):
        out.setdefault(r["profile"]["name"], r["profile"])
    return out


def stratified_sample(df: pd.DataFrame, n: int, by: list[str], seed: int = 0) -> pd.DataFrame:
    """About n rows, equal share per stratum (smaller strata kept whole)."""
    groups = list(df.groupby(by))
    per = max(1, n // len(groups))
    parts = [g.sample(n=min(per, len(g)), random_state=seed) for _, g in groups]
    return pd.concat(parts).reset_index(drop=True)
