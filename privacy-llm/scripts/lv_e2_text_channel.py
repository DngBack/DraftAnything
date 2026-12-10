"""E2 / attack A6: how much do the redacted query q̂ (what the cloud legitimately sees) and A reveal about the
removed private spans, beyond A alone? CPU.

    python scripts/lv_e2_text_channel.py   -> reports/latentvault/e2_text_channel.json

Attackers (multi-label, one logistic regression per span type, trained on the train split):
  base  = one-hot(A)                  (A-only)
  text  = one-hot(A) + TF-IDF(q̂)       (A + redacted query)
Excess of the text channel = text - base (recall@|S|, micro-AUC); bits: max over span types of the per-type CE gain
(lower bound on the joint I(S; q̂ | A)) and the per-type sum (exposure, not a bound).
Datasets: Pri-DDXPlus / Pri-NLICE / Pri-SLJA (A = original answer; DDXPlus also coarse A) and D1 (coarse tasks).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

from privacy_llm.config import PROJECT_ROOT, REPORT_DIR  # noqa: E402
from privacy_llm.latent import ddxplus as DX  # noqa: E402
from privacy_llm.latent import leakage as L  # noqa: E402
from privacy_llm.latent import pri_data as P  # noqa: E402
from privacy_llm.latent.attacks import probes  # noqa: E402


def evaluate(tr_text, tr_a, tr_spans, te_text, te_a, te_spans):
    vocab = sorted({s for sp in tr_spans + te_spans for s in sp})
    idx = {s: i for i, s in enumerate(vocab)}

    def Y(spans):
        y = np.zeros((len(spans), len(vocab)), dtype=np.int8)
        for i, sp in enumerate(spans):
            y[i, [idx[s] for s in sp]] = 1
        return y

    Ytr, Yte = Y(tr_spans), Y(te_spans)
    A_tr, avocab = probes.onehot(tr_a)
    A_te, _ = probes.onehot(te_a, avocab)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_tr, X_te = vec.fit_transform(tr_text), vec.transform(te_text)
    prior = np.tile(Ytr.mean(0), (len(te_a), 1))
    P_base = probes.multilabel_probe(A_tr, Ytr, A_te)
    P_text = probes.multilabel_probe(probes.hstack(A_tr, X_tr), Ytr, probes.hstack(A_te, X_te))
    out = {}
    for name, Pm in (("prior", prior), ("base_A", P_base), ("text_A_qhat", P_text)):
        out[name] = {"recall": 100 * L.recall_at_true_k(Pm, Yte), "auc": L.micro_auc(Pm, Yte),
                     "bits_vs_prior": float(L.bits_gain(prior, Pm, Yte).sum())}
    out["excess_text"] = {k: out["text_A_qhat"][k] - out["base_A"][k] for k in ("recall", "auc", "bits_vs_prior")}
    gains = L.bits_gain(P_base, P_text, Yte)
    out["excess_text"]["bits_lower_joint"] = L.joint_lower_bound(gains)  # max_j: valid lower bound on I(S; q̂ | A)
    out["excess_text"]["bits_exposure_sum"] = float(gains.sum())          # per-attribute exposure (not a bound)
    out["n_types"], out["n_test"] = len(vocab), len(te_a)
    return out


def main():
    res = {}
    for ds in P.SPECS:
        tr, te = P.load(ds, "train"), P.load(ds, "test")
        tasks = {"answer": lambda a: a}
        if ds == "ddxplus":
            tasks.update({t: (lambda a, t=t: DX.coarse_label(a, t)) for t in ("sys", "urg")})
        for tname, fn in tasks.items():
            r = evaluate([x.redacted for x in tr], [fn(x.answer) for x in tr], [list(x.spans) for x in tr],
                         [x.redacted for x in te], [fn(x.answer) for x in te], [list(x.spans) for x in te])
            res[f"{ds}/{tname}"] = r
            print(f"{ds}/{tname}: base {r['base_A']['recall']:.1f} -> +q̂ {r['text_A_qhat']['recall']:.1f} "
                  f"(excess {r['excess_text']['recall']:+.1f} recall, {r['excess_text']['auc']:+.3f} AUC, "
                  f"lower {r['excess_text']['bits_lower_joint']:.2f} / exposure {r['excess_text']['bits_exposure_sum']:.2f} bits)", flush=True)
    d1 = PROJECT_ROOT / "data" / "latent" / "d1"
    if (d1 / "train.jsonl").exists():
        tr = [json.loads(line) for line in open(d1 / "train.jsonl")][:20000]
        te = [json.loads(line) for line in open(d1 / "test.jsonl")][:5000]
        for t in ("dx", "sys", "urg"):
            r = evaluate([x["question_mask"] for x in tr], [x[t] for x in tr], [x["restore"] for x in tr],
                         [x["question_mask"] for x in te], [x[t] for x in te], [x["restore"] for x in te])
            res[f"d1/{t}"] = r
            print(f"d1/{t}: base {r['base_A']['recall']:.1f} -> +q̂ {r['text_A_qhat']['recall']:.1f} "
                  f"(excess {r['excess_text']['recall']:+.1f} recall, {r['excess_text']['auc']:+.3f} AUC, "
                  f"lower {r['excess_text']['bits_lower_joint']:.2f} / exposure {r['excess_text']['bits_exposure_sum']:.2f} bits)", flush=True)
    (REPORT_DIR / "latentvault" / "e2_text_channel.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
