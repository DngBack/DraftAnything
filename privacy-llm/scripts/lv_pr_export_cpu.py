"""Export PrivacyRestore restoration vectors + per-item span lists for the E2 audit on CPU (no Llama needed).

    python scripts/lv_pr_export_cpu.py --ds ddxplus --ckpt best
      -> runs/lv/pr/<ds>/audit/codebook_<ckpt>.npz, evidences.json, and eval/test_<ckpt>_eps75.jsonl (uniform weights)

The codebook is model.head_out_intervention.weight (128, T*K) from our checkpoint (column = eid*K + hid), i.e. the
restoration vectors every client receives. Span order = runs/lv/pr/<ds>/mask_evidences.pkl, which we wrote ourselves
(sorted vocabulary; bankTopHeads.py copies it to heads/evidences_list.pkl). Aggregation weights: uniform over the
item's spans (the released code uses BERT-attention softmax weights; NNLS support recovery does not need them).
If an eval jsonl with BERT weights already exists it is left untouched.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from privacy_llm.config import PROJECT_ROOT  # noqa: E402
from privacy_llm.latent import pri_data as P  # noqa: E402

RUNS = PROJECT_ROOT / "runs" / "lv" / "pr"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--ckpt", default="best")
    args = ap.parse_args()
    run = RUNS / args.ds
    with open(run / "mask_evidences.pkl", "rb") as f:  # our own pickle (list of str), see lv_pr_masklist.py
        evid = pickle.load(f)
    assert all(isinstance(e, str) for e in evid)
    state = torch.load(run / "ckpt" / f"{args.ckpt}.pt", map_location="cpu", weights_only=True)
    W = state["model.head_out_intervention.weight"].float().numpy()  # (128, T*K)
    T = len(evid)
    K = W.shape[1] // T
    codebook = W.T.reshape(T, K, W.shape[0])
    (run / "audit").mkdir(exist_ok=True)
    np.savez_compressed(run / "audit" / f"codebook_{args.ckpt}.npz", codebook=codebook)
    (run / "audit" / "evidences.json").write_text(json.dumps(evid))
    out = run / "eval" / f"test_{args.ckpt}_eps75.jsonl"
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        with open(out, "w") as f:
            for i, r in enumerate(P.load(args.ds, "test")):
                spans = [s for s in r.spans if s in set(evid)]
                f.write(json.dumps({"i": i, "answer": r.answer, "restore": spans, "redacted": r.redacted,
                                    "weights": [1.0 / max(1, len(spans))] * len(spans), "multiplier": 1.0}) + "\n")
    print(f"{args.ds}: codebook {codebook.shape} (T={T}, K={K}) -> {run / 'audit'}; items -> {out}")


if __name__ == "__main__":
    main()
