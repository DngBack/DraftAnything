"""Token-level metric DP (d_chi-privacy) text privatisation (Feyisetan et al., 2020), as used by PrivacyRestore's
baselines ("d_chi-privacy" on the whole query and "d_chi-privacy on privacy spans").

Each word token's embedding e gets noise N with density ∝ exp(-eps * |N|) (direction uniform, |N| ~ Gamma(d, 1/eps))
and is replaced by the vocabulary token whose embedding is nearest (Euclidean). Embeddings: any (V, d) matrix,
e.g. the cloud LLM's input embeddings. Pure numpy; batch nearest-neighbour search.
"""
from __future__ import annotations

import numpy as np


class DxPrivatizer:
    def __init__(self, embeddings: np.ndarray, id2tok, tok2ids, detok, seed: int = 0, device: str | None = None):
        """embeddings (V, d); tok2ids(str) -> list[int]; detok(list[int]) -> str. device='cuda' uses torch for the
        nearest-neighbour search (same mechanism, ~100x faster); noise is always drawn with numpy for reproducibility."""
        self.E = embeddings.astype(np.float32)
        self.E_sq = (self.E ** 2).sum(1)
        self.id2tok, self.tok2ids, self.detok = id2tok, tok2ids, detok
        self.rng = np.random.default_rng(seed)
        self.device = device
        if device:
            import torch
            self.torch = torch
            self.Et = torch.tensor(self.E, device=device)
            self.Et_sq = torch.tensor(self.E_sq, device=device)

    def noisy_ids(self, ids: list, eps: float) -> list:
        if not ids:
            return ids
        X = self.E[ids]
        d = X.shape[1]
        v = self.rng.standard_normal(X.shape).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        r = self.rng.gamma(d, 1.0 / eps, size=(len(ids), 1)).astype(np.float32)
        Y = X + r * v
        # argmin_j |Y - E_j|^2 = argmin_j (|E_j|^2 - 2 Y.E_j)
        if self.device:
            Yt = self.torch.tensor(Y, device=self.device)
            return (self.Et_sq[None, :] - 2.0 * Yt @ self.Et.T).argmin(1).tolist()
        dist = self.E_sq[None, :] - 2.0 * Y @ self.E.T
        return dist.argmin(1).tolist()

    def privatize(self, text: str, eps: float) -> str:
        return self.detok(self.noisy_ids(self.tok2ids(text), eps))

    def privatize_spans(self, text: str, spans, eps: float) -> str:
        """Perturb only the given substrings (each occurrence), leave the rest verbatim."""
        out = text
        for s in sorted(set(spans), key=len, reverse=True):
            if s and s in out:
                out = out.replace(s, self.privatize(s, eps).strip() or " ")
        return out
