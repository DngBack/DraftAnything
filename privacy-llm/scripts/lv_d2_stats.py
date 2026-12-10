"""D2 (Pri-MedQA) criterion C3 on CPU: how well do the authorized answer A, and A + the redacted vignette q̂,
reveal which sensitive categories were removed?   -> reports/latentvault/d2_stats.json

Per category (multi-label): logistic regression on TF-IDF(answer) [A-only] and TF-IDF(answer) + TF-IDF(q̂).
C3 (LATENTVAULT_SPEC §6) asks for A-only AUC <= 0.8 on the sensitive attributes.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from privacy_llm.config import PROJECT_ROOT, REPORT_DIR  # noqa: E402
from privacy_llm.latent import medqa as M  # noqa: E402
from privacy_llm.latent.attacks import probes  # noqa: E402

D2 = PROJECT_ROOT / "data" / "latent" / "d2"


def main():
    tr = [json.loads(line) for split in ("train", "dev") for line in open(D2 / f"{split}.jsonl")]
    te = [json.loads(line) for line in open(D2 / "test.jsonl")]
    cats = list(M.CATEGORIES)
    Ytr = np.array([[c in r["categories"] for c in cats] for r in tr], dtype=np.int8)
    Yte = np.array([[c in r["categories"] for c in cats] for r in te], dtype=np.int8)
    va = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    vq = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    A_tr, A_te = va.fit_transform([r["answer"] for r in tr]), va.transform([r["answer"] for r in te])
    Q_tr, Q_te = vq.fit_transform([r["redacted"] for r in tr]), vq.transform([r["redacted"] for r in te])
    P_a = probes.multilabel_probe(A_tr, Ytr, A_te, C=1.0)
    P_aq = probes.multilabel_probe(probes.hstack(A_tr, Q_tr), Ytr, probes.hstack(A_te, Q_te), C=1.0)
    out = {"n_train": len(tr), "n_test": len(te), "per_category": {}}
    for j, c in enumerate(cats):
        if Yte[:, j].min() == Yte[:, j].max():
            continue
        out["per_category"][c] = {"positives_test": int(Yte[:, j].sum()),
                                  "auc_A_only": float(roc_auc_score(Yte[:, j], P_a[:, j])),
                                  "auc_A_plus_redacted": float(roc_auc_score(Yte[:, j], P_aq[:, j]))}
        print(c, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in out["per_category"][c].items()}))
    out["macro_auc_A_only"] = float(np.mean([v["auc_A_only"] for v in out["per_category"].values()]))
    out["macro_auc_A_plus_redacted"] = float(np.mean([v["auc_A_plus_redacted"] for v in out["per_category"].values()]))
    print("macro", round(out["macro_auc_A_only"], 3), round(out["macro_auc_A_plus_redacted"], 3))
    (REPORT_DIR / "latentvault" / "d2_stats.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
