"""Local task solvers the client can run without any cloud call (the baseline Proposition 1 points to)."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def tfidf_lr(train_texts, train_labels, test_texts, C: float = 10.0):
    """Returns (classes, (n_test, n_classes) probabilities)."""
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(max_iter=3000, C=C)
    clf.fit(vec.fit_transform(train_texts), list(train_labels))
    return list(clf.classes_), clf.predict_proba(vec.transform(test_texts))


def mc1_hits(classes, proba: np.ndarray, options_list, answers) -> np.ndarray:
    """1 if the correct option has the highest score among the item's options (unknown option -> -1)."""
    idx = {c: i for i, c in enumerate(classes)}
    hits = []
    for p, opts, ans in zip(proba, options_list, answers):
        scores = [p[idx[o]] if o in idx else -1.0 for o in opts]
        hits.append(opts[int(np.argmax(scores))] == ans)
    return np.array(hits, dtype=float)


def top1_hits(classes, proba: np.ndarray, answers) -> np.ndarray:
    return np.array([classes[int(np.argmax(p))] == a for p, a in zip(proba, answers)], dtype=float)
