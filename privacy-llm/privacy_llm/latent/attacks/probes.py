"""Attack A1: conditional multi-label probes predicting private span types.

Base attacker features = (one-hot A, public features); latent attacker = base features + observed
channel. Columns that are constant in training are predicted by their training rate.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


def onehot(labels, vocab=None):
    vocab = sorted(set(labels)) if vocab is None else vocab
    idx = {v: i for i, v in enumerate(vocab)}
    m = sparse.lil_matrix((len(labels), len(vocab)), dtype=np.float32)
    for r, lab in enumerate(labels):
        if lab in idx:
            m[r, idx[lab]] = 1.0
    return m.tocsr(), vocab


def hstack(*blocks):
    mats = [b if sparse.issparse(b) else sparse.csr_matrix(np.asarray(b, dtype=np.float32)) for b in blocks]
    return sparse.hstack(mats).tocsr()


def multilabel_probe(X_tr, Y_tr: np.ndarray, X_te, kind: str = "lr", C: float = 1.0, seed: int = 0) -> np.ndarray:
    """Returns (n_test, T) probabilities."""
    Y_tr = np.asarray(Y_tr)
    n_te = X_te.shape[0]
    rate = Y_tr.mean(0)
    P = np.tile(rate, (n_te, 1)).astype(float)
    cols = np.where((rate > 0) & (rate < 1))[0]
    if kind == "lr":
        for j in cols:
            clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear")
            clf.fit(X_tr, Y_tr[:, j])
            P[:, j] = clf.predict_proba(X_te)[:, 1]
    elif kind == "mlp":
        Xd_tr = X_tr.toarray() if sparse.issparse(X_tr) else X_tr
        Xd_te = X_te.toarray() if sparse.issparse(X_te) else X_te
        clf = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, max_iter=300, random_state=seed)
        clf.fit(Xd_tr, Y_tr[:, cols])
        P[:, cols] = clf.predict_proba(Xd_te)
    else:
        raise ValueError(kind)
    return P
