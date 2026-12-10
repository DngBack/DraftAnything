"""Leakage metrics for excess leakage beyond the authorized output A (docs/LATENTVAULT_SPEC.md §4).

Conventions: Y is an (n, T) 0/1 matrix of private attributes (span types); attacker outputs are
(n, T) scores or probabilities. 'base' attackers see (A, public context); 'latent' attackers see
(A, public context, observed channel). Excess leakage estimates are latent minus base.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

LN2 = math.log(2)


def recall_at_true_k(scores: np.ndarray, Y: np.ndarray) -> float:
    """Mean over rows with |S|>0 of |top-|S| ∩ S| / |S| (ties broken by index)."""
    vals = []
    for s, y in zip(np.asarray(scores), np.asarray(Y)):
        k = int(y.sum())
        if k == 0:
            continue
        top = np.argsort(-s, kind="stable")[:k]
        vals.append(y[top].sum() / k)
    return float(np.mean(vals)) if vals else float("nan")


def micro_auc(scores: np.ndarray, Y: np.ndarray) -> float:
    return float(roc_auc_score(np.asarray(Y).ravel(), np.asarray(scores).ravel()))


def binary_ce_bits(P: np.ndarray, Y: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-attribute mean binary cross-entropy in bits."""
    P = np.clip(np.asarray(P, dtype=float), eps, 1 - eps)
    Y = np.asarray(Y, dtype=float)
    return -(Y * np.log2(P) + (1 - Y) * np.log2(1 - P)).mean(axis=0)


def bits_gain(P_base: np.ndarray, P_latent: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Per-attribute CE(base) - CE(latent) in bits. With a Bayes-optimal base this lower-bounds
    I(S_j; Z | A, C) (Barber–Agakov); positive = the observed channel helps the attacker.

    Aggregation: max_j is a lower bound on the JOINT excess leakage I(S; Z | A, C) (each I(S_j; Z|..) <= it);
    the sum over j is NOT (shared factors are counted once per attribute) — report it only as per-attribute
    exposure. See `joint_lower_bound`."""
    return binary_ce_bits(P_base, Y) - binary_ce_bits(P_latent, Y)


def joint_lower_bound(gains: np.ndarray) -> float:
    """Valid lower bound on I(S; Z | A, C) from per-attribute gains (up to estimation error): max_j gain_j."""
    return float(max(0.0, np.max(gains)))


def entropy_bits(z, miller_madow: bool = True) -> float:
    counts = np.array(list(Counter(z).values()), dtype=float)
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts / n
    h = float(-(p * np.log2(p)).sum())
    if miller_madow:
        h += (len(counts) - 1) / (2 * n * LN2)
    return h


def conditional_entropy_bits(z, a, miller_madow: bool = True) -> float:
    """Plug-in H(Z | A) in bits. For a deterministic discrete code Z = E(S, C) this equals the
    excess leakage I(S; Z | A, C) when C is constant within A-groups, and upper-bounds it otherwise
    (docs/LATENTVAULT_SPEC.md, Proposition 2)."""
    groups = defaultdict(list)
    for zi, ai in zip(z, a):
        groups[ai].append(zi)
    n = len(z)
    return float(sum(len(g) / n * entropy_bits(g, miller_madow) for g in groups.values()))


def bootstrap_ci(stat, n_rows: int, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """stat(idx) -> float on a row subset. Returns (point estimate, lo, hi) percentile interval."""
    rng = np.random.default_rng(seed)
    point = stat(np.arange(n_rows))
    boots = [stat(rng.integers(0, n_rows, n_rows)) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


class CountPosterior:
    """p(attribute present | key) by counting with add-`alpha` smoothing (Bernoulli per attribute).
    With key = authorized output A this is the A-only base attacker; unseen keys fall back to the prior."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, keys, Y: np.ndarray) -> "CountPosterior":
        Y = np.asarray(Y, dtype=float)
        self.T = Y.shape[1]
        self.prior = (Y.sum(0) + self.alpha) / (len(Y) + 2 * self.alpha)
        sums, counts = defaultdict(lambda: np.zeros(self.T)), Counter()
        for k, y in zip(keys, Y):
            sums[k] += y
            counts[k] += 1
        self.table = {k: (sums[k] + self.alpha) / (counts[k] + 2 * self.alpha) for k in counts}
        return self

    def predict(self, keys) -> np.ndarray:
        return np.stack([self.table.get(k, self.prior) for k in keys])
