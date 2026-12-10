"""Attack A2: decompose an observed meta/steering vector on the PUBLIC restoration-vector codebook.

PrivacyRestore releases one restoration vector per span type to every client, so the meta vector
is a (noisy) non-negative combination of a public codebook. Non-negative least squares recovers
which span types were aggregated. Codebook layout: (T, H, dh) = (types, edited heads, head dim).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def center_heads(observed: np.ndarray) -> np.ndarray:
    """Remove each head's coordinate mean: exactly cancels noise of the form c_h * 1 (released code)."""
    return observed - observed.mean(axis=-1, keepdims=True)


def nnls_global(observed: np.ndarray, codebook: np.ndarray, center: bool = False) -> np.ndarray:
    """observed ≈ sum_t w_t codebook[t] (up to one global scale). Returns w (T,) >= 0."""
    if center:
        observed, codebook = center_heads(observed), center_heads(codebook)
    A = codebook.reshape(codebook.shape[0], -1).T
    w, _ = nnls(A, observed.reshape(-1), maxiter=50 * A.shape[1])
    return w


def nnls_per_head_normalized(observed: np.ndarray, codebook: np.ndarray, iters: int = 5,
                             center: bool = False) -> np.ndarray:
    """observed[h] = (R_h w) / |R_h w| with unknown w >= 0 (released per-head normalisation).
    Alternate: solve NNLS for w with per-head scales fixed, then reset scale_h = |R_h w|."""
    if center:
        observed, codebook = center_heads(observed), center_heads(codebook)
    T, H, dh = codebook.shape
    A = codebook.reshape(T, -1).T
    scale = np.ones(H)
    w = np.zeros(T)
    for _ in range(iters):
        target = (observed * scale[:, None]).reshape(-1)
        w, _ = nnls(A, target, maxiter=50 * T)
        fitted = np.einsum("t,thd->hd", w, codebook)
        norms = np.linalg.norm(fitted, axis=-1)
        if not np.all(norms > 0):
            break
        scale = norms
    return w
