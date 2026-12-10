"""PrivacyRestore (Zeng et al., ACL 2025) mechanisms as released vs. as described in the paper.

Static reading of external/privacyrestore @ 099ee08 (docs/LATENTVAULT_PLAN.md §2.2):
  * released eval path (`lt_modulated_vector_add_new_direction` -> `DX_privacy.add_noise_to_embedding`)
    passes a (batch=1, seq, head_dim) tensor, so the "dimension" is shape[0] = 1: the noise is ONE
    scalar ~ Laplace(0, 1/eps) added to every coordinate of the head's steering delta (span{1}).
  * paper Eq. 3 / `get_interventions`: d-dimensional multivariate Laplace, |N| ~ Gamma(d, 1/eps),
    direction uniform, added to the globally normalised meta vector (d = K * head_dim).
These numpy re-implementations mirror that behaviour so the audit can apply each mechanism to the
same restoration vectors.
"""
from __future__ import annotations

import numpy as np


def released_noise(delta: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
    """Mirror of dx_utils.DX_privacy.add_noise_to_embedding on the eval path: uses shape[0] as d."""
    d = delta.shape[0]
    v = rng.standard_normal(d)
    noise = rng.gamma(d, 1.0 / eps) * v / np.linalg.norm(v)  # shape (d,)
    if delta.ndim > 1 and d == 1:
        return delta + noise.reshape((1,) * delta.ndim)  # broadcast the single scalar everywhere
    return delta + noise.reshape((d,) + (1,) * (delta.ndim - 1))


def faithful_noise(z: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
    """Paper Eq. 3: R = Z + N, p(N) ∝ exp(-eps |N|) on the flattened vector."""
    flat = z.reshape(-1)
    v = rng.standard_normal(flat.size)
    n = rng.gamma(flat.size, 1.0 / eps) * v / np.linalg.norm(v)
    return (flat + n).reshape(z.shape)


def meta_vector_global(codebook: np.ndarray, weights: dict) -> np.ndarray:
    """Paper Eq. 1–2: sum_s w_s r^{c_s} over the concatenated heads, then L2-normalise.
    codebook: (T, H, dh); weights: {type index: w}. Returns (H, dh)."""
    z = sum(w * codebook[t] for t, w in weights.items())
    return z / np.linalg.norm(z)


def meta_vector_per_head(codebook: np.ndarray, weights: dict) -> np.ndarray:
    """Released code (common_utils.py:239): normalise each head's direction separately. (H, dh)."""
    z = sum(w * codebook[t] for t, w in weights.items())
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def expected_faithful_noise_norm(d: int, eps: float) -> float:
    return d / eps
