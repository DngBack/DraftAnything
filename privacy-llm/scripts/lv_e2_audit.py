"""E2: excess-leakage audit of PrivacyRestore's transmitted meta vector (CPU).

    python scripts/lv_e2_audit.py --ds ddxplus [--ckpt best] [--split test]
      -> reports/latentvault/e2_audit_<ds>_<ckpt>.json

Inputs from scripts/lv_pr_eval.py: runs/lv/pr/<ds>/audit/codebook_<ckpt>.npz (T, K, 128 restoration vectors,
public to every client), evidences.json, and eval/<split>_<ckpt>_eps75.jsonl (per-item private spans, BERT
attention weights, multiplier). Channels (what the cloud receives in each configuration):
  released   per-head normalised direction + one scalar Laplace(1/eps) per head (authors' eval code)
  global     paper Eq. 1-2 meta vector, no noise (= authors' training path)
  faithful   paper Eq. 3: global meta vector + multivariate Laplace, |N| ~ Gamma(d, 1/eps)
Attacks: A2 NNLS on the public codebook (centred per head for `released`); scores fused with the base
attacker's posterior. Base attacker = (A, q̂): logistic regression on one-hot(A) + TF-IDF(redacted query) (spec §4); A-only reported too.
Excess = latent - base in recall@|S| and micro-AUC; A = original answer and, for DDXPlus, coarse A.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from privacy_llm.config import PROJECT_ROOT, REPORT_DIR  # noqa: E402
from privacy_llm.latent import ddxplus  # noqa: E402
from privacy_llm.latent import leakage as L  # noqa: E402
from privacy_llm.latent import pri_data as P  # noqa: E402
from privacy_llm.latent import privacyrestore as PR  # noqa: E402
from privacy_llm.latent.attacks import dictionary as D  # noqa: E402

RUNS = PROJECT_ROOT / "runs" / "lv" / "pr"


def channel_vector(cfg, codebook, ids, weights, eps, rng):
    w = {t: wt for t, wt in zip(ids, weights)}
    if cfg == "released":
        u = PR.meta_vector_per_head(codebook, w)
        return np.stack([PR.released_noise(u[h][None, None], eps, rng)[0, 0] for h in range(u.shape[0])])
    z = PR.meta_vector_global(codebook, w)
    return PR.faithful_noise(z, eps, rng) if cfg == "faithful" else z


def attack_scores(cfg, obs, codebook):
    if cfg == "released":
        return D.nnls_per_head_normalized(obs, codebook, center=True)
    return D.nnls_global(obs, codebook)


def rank_fuse(latent: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Latent attacker that also knows A: NNLS weights first, base posterior breaks ties / fills the rest."""
    lat = latent / (latent.max(axis=1, keepdims=True) + 1e-12)
    return lat + 1e-3 * base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--split", default="test")
    ap.add_argument("--eps", type=float, default=75)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = RUNS / args.ds
    cb = np.load(run / "audit" / f"codebook_{args.ckpt}.npz")["codebook"].astype(np.float64)
    evid = json.loads((run / "audit" / "evidences.json").read_text())
    tid = {e: i for i, e in enumerate(evid)}
    rows = [json.loads(line) for line in open(run / "eval" / f"{args.split}_{args.ckpt}_eps{args.eps:g}.jsonl")]
    rows = [r for r in rows if r["restore"]]
    if args.limit:
        rows = rows[: args.limit]
    T = len(evid)
    Y = np.zeros((len(rows), T), dtype=np.int8)
    for i, r in enumerate(rows):
        Y[i, [tid[s] for s in r["restore"] if s in tid]] = 1

    train = P.load(args.ds, "train")
    Ytr = np.zeros((len(train), T), dtype=np.int8)
    for i, r in enumerate(train):
        Ytr[i, [tid[s] for s in r.spans if s in tid]] = 1
    tasks = {"answer": lambda a: a}
    if args.ds == "ddxplus":
        for t in ("sev", "sys", "urg"):
            tasks[t] = lambda a, t=t: ddxplus.coarse_label(a, t)

    rng = np.random.default_rng(args.seed)
    result = {"ds": args.ds, "ckpt": args.ckpt, "n": len(rows), "T": T, "K": int(cb.shape[1]), "eps": args.eps,
              "faithful_noise_norm_expected": PR.expected_faithful_noise_norm(cb.shape[1] * cb.shape[2], args.eps),
              "channels": {}}
    latent = {}
    for cfg in ("released", "global", "faithful"):
        S = np.zeros((len(rows), T))
        for i, r in enumerate(rows):
            ids = [tid[s] for s in r["restore"] if s in tid]
            obs = channel_vector(cfg, cb, ids, r["weights"][: len(ids)], args.eps, rng)
            S[i] = attack_scores(cfg, obs, cb)
        latent[cfg] = S
        result["channels"][cfg] = {"A2_alone": {"recall": 100 * L.recall_at_true_k(S, Y),
                                                "auc": L.micro_auc(S + 1e-9 * rng.random(S.shape), Y)}}
        print(cfg, result["channels"][cfg], flush=True)

    result["by_task"] = {}
    from sklearn.feature_extraction.text import TfidfVectorizer
    from privacy_llm.latent.attacks import probes
    test_recs = P.load(args.ds, "test")
    red_te = [test_recs[r["i"]].redacted for r in rows]
    red_tr = [r.redacted for r in train]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    Q_tr, Q_te = vec.fit_transform(red_tr), vec.transform(red_te)
    for name, fn in tasks.items():
        keys_tr = [fn(r.answer) for r in train]
        keys_te = [fn(r["answer"]) for r in rows]
        base_a = L.CountPosterior().fit(keys_tr, Ytr).predict(keys_te)
        A_tr, av = probes.onehot(keys_tr)
        A_te, _ = probes.onehot(keys_te, av)
        base = probes.multilabel_probe(probes.hstack(A_tr, Q_tr), Ytr, probes.hstack(A_te, Q_te))  # spec: (A, q̂)
        entry = {"A_only_recall": 100 * L.recall_at_true_k(base_a, Y), "base_recall": 100 * L.recall_at_true_k(base, Y),
                 "base_auc": L.micro_auc(base, Y)}
        for cfg, S in latent.items():
            fused = rank_fuse(S, base)
            rec, auc = 100 * L.recall_at_true_k(fused, Y), L.micro_auc(fused, Y)
            entry[cfg] = {"recall": rec, "auc": auc, "excess_recall": rec - entry["base_recall"],
                          "excess_auc": auc - entry["base_auc"]}
        result["by_task"][name] = entry
        print(name, json.dumps({k: (round(v, 2) if isinstance(v, float) else {kk: round(vv, 3) for kk, vv in v.items()})
                                for k, v in entry.items()}), flush=True)
    out = REPORT_DIR / "latentvault" / f"e2_audit_{args.ds}_{args.ckpt}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
