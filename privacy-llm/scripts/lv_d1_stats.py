"""D1 (DDXPlus-coarse) diagnostics per task: local solver accuracy (C1) and A-only leakage room (C3).

    python scripts/lv_d1_stats.py   -> reports/latentvault/d1_stats.json   (CPU, ~5 min)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from privacy_llm.config import PROJECT_ROOT, REPORT_DIR  # noqa: E402
from privacy_llm.latent import ddxplus as DX  # noqa: E402
from privacy_llm.latent import leakage as L  # noqa: E402
from privacy_llm.latent.baselines import local_solver as LS  # noqa: E402

D1 = PROJECT_ROOT / "data" / "latent" / "d1"


def load(split, n=None):
    rows = [json.loads(line) for line in open(D1 / f"{split}.jsonl")]
    return rows[:n] if n else rows


def main():
    train, test = load("train", 30000), load("test", 5000)
    vocab = sorted({s for r in train + test for s in r["restore"]})
    idx = {s: i for i, s in enumerate(vocab)}

    def Y(rows):
        y = np.zeros((len(rows), len(vocab)), dtype=np.int8)
        for i, r in enumerate(rows):
            y[i, [idx[s] for s in r["restore"]]] = 1
        return y

    Ytr, Yte = Y(train), Y(test)
    prior = L.CountPosterior().fit(["_"] * len(train), Ytr).predict(["_"] * len(test))
    out = {"n_train": len(train), "n_test": len(test), "n_private_types": len(vocab),
           "mean_private_per_record": float(Yte.sum(1).mean()),
           "prior": {"recall": 100 * L.recall_at_true_k(prior, Yte), "auc": L.micro_auc(prior, Yte)}, "tasks": {}}
    for t in DX.TASKS:
        ytr, yte = [r[t] for r in train], [r[t] for r in test]
        res = {"n_classes": len(set(ytr))}
        for field in ("question_init", "question_mask"):
            classes, proba = LS.tfidf_lr([r[field] for r in train], ytr, [r[field] for r in test])
            res[f"local_top1_{field}"] = 100 * float(LS.top1_hits(classes, proba, yte).mean())
        post = L.CountPosterior().fit(ytr, Ytr).predict(yte)
        res["a_only_recall"] = 100 * L.recall_at_true_k(post, Yte)
        res["a_only_auc"] = L.micro_auc(post, Yte)
        res["a_only_bits_per_type"] = float(L.bits_gain(prior, post, Yte).sum())
        out["tasks"][t] = res
        print(t, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}), flush=True)
    print("prior", out["prior"])
    (REPORT_DIR / "latentvault" / "d1_stats.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
