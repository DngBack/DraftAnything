"""E0 (LatentVault): can a client-size model solve the PrivacyRestore tasks locally, and how much of the
private spans does the authorized output A alone reveal (original answer and coarse A for DDXPlus)?

    python scripts/lv_e0_local_solver.py      # CPU only, ~3 min -> reports/latentvault/e0_local_solver.json

Needs external/privacyrestore (see README) and, for coarse A, data/raw/ddxplus/release_conditions.json.
Local solver = TF-IDF (1-2 grams) + logistic regression on train_finetune.json; MC1 = correct option has the
highest class probability among the 4 options. 'dedup' = test items whose (private span set, answer) never
occurs in train. A-only attacker = p(span type | A) counted on train. 95% CIs: bootstrap over test items.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from privacy_llm.config import REPORT_DIR  # noqa: E402
from privacy_llm.latent import ddxplus  # noqa: E402
from privacy_llm.latent import leakage as L  # noqa: E402
from privacy_llm.latent import pri_data as P  # noqa: E402
from privacy_llm.latent.baselines import local_solver as LS  # noqa: E402

OUT = REPORT_DIR / "latentvault"
PAPER_MC1 = {"ddxplus": (64.88, 62.97, 33.57), "nlice": (80.30, 62.23, 27.07), "slja": (69.57, 35.47, 24.92)}


def ci(values: np.ndarray, n_boot: int = 1000) -> list:
    p, lo, hi = L.bootstrap_ci(lambda i: 100 * float(np.mean(values[i])), len(values), n_boot=n_boot)
    return [round(p, 2), round(lo, 2), round(hi, 2)]


def solver(train, test, field):
    classes, proba = LS.tfidf_lr([getattr(r, field) for r in train], [r.answer for r in train],
                                 [getattr(r, field) for r in test])
    mc1 = LS.mc1_hits(classes, proba, [r.options for r in test], [r.answer for r in test])
    top1 = LS.top1_hits(classes, proba, [r.answer for r in test])
    return mc1, top1, len(classes)


def a_only(train, test, keyfn):
    vocab = P.span_vocab(train, test)
    Ytr, Yte = P.multi_hot(train, vocab), P.multi_hot(test, vocab)
    prior = L.CountPosterior().fit(["_"] * len(train), Ytr).predict(["_"] * len(test))
    post = L.CountPosterior().fit([keyfn(r) for r in train], Ytr).predict([keyfn(r) for r in test])
    return {"recall_prior": round(100 * L.recall_at_true_k(prior, Yte), 2),
            "recall_given_A": round(100 * L.recall_at_true_k(post, Yte), 2),
            "auc_prior": round(L.micro_auc(prior, Yte), 4), "auc_given_A": round(L.micro_auc(post, Yte), 4),
            "n_A_values": len({keyfn(r) for r in train})}


def main() -> None:
    if not P.DATA_DIR.is_dir():
        sys.exit(f"missing {P.DATA_DIR}: see README (git clone PrivacyRestore into external/privacyrestore)")
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    for ds in P.SPECS:
        train, test = P.load(ds, "train"), P.load(ds, "test")
        sig = {P.signature(r) for r in train}
        fresh = np.array([P.signature(r) not in sig for r in test])
        mc1_full, top1_full, n_cls = solver(train, test, "question")
        mc1_red, _, _ = solver(train, test, "redacted")
        r = {
            "n_train": len(train), "n_test": len(test), "n_test_dedup": int(fresh.sum()),
            "paper_mc1": dict(zip(["no_protection", "privacyrestore", "no_restoration"], PAPER_MC1[ds])),
            "local_mc1_full": ci(mc1_full), "local_mc1_full_dedup": ci(mc1_full[fresh]),
            "local_top1_full": ci(top1_full), "n_classes": n_cls,
            "local_mc1_redacted": ci(mc1_red), "local_mc1_redacted_dedup": ci(mc1_red[fresh]),
            "a_only": {"answer": a_only(train, test, lambda x: x.answer)},
            "answer_verbatim_in_redacted_pct": round(100 * np.mean([P.answer_in_redacted(x) for x in test]), 2),
        }
        if ds == "ddxplus" and (ddxplus.DDX_DIR / "release_conditions.json").exists():
            for task in ("sev", "sys", "urg"):
                r["a_only"][task] = a_only(train, test, lambda x, t=task: ddxplus.coarse_label(x.answer, t))
        result[ds] = r
        print(f"== {ds}: train {len(train)} / test {len(test)} (dedup {fresh.sum()}) | paper MC1 {PAPER_MC1[ds]}")
        print(f"   local MC1 full {r['local_mc1_full']} dedup {r['local_mc1_full_dedup']} | top-1/{n_cls} "
              f"{r['local_top1_full']} | redacted {r['local_mc1_redacted']} dedup {r['local_mc1_redacted_dedup']}")
        for k, v in r["a_only"].items():
            print(f"   A-only[{k:6s}|{v['n_A_values']:3d} values] recall@|S| {v['recall_prior']} -> {v['recall_given_A']} "
                  f"| AUC {v['auc_prior']} -> {v['auc_given_A']}")
    (OUT / "e0_local_solver.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {OUT / 'e0_local_solver.json'}")


if __name__ == "__main__":
    main()
