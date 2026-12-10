"""E1 evaluation driver: MC1/MC2 of PrivacyRestore under each noise configuration + audit export (.venv-pr).

Configs (docs/LATENTVAULT_PLAN.md §2.2):
  full             no protection: base_infer_mc_score on question_init
  none             no restoration: base_infer_mc_score on question_mask
  released         authors' eval path (per-head normalisation) + DX_privacy(75)  == Training/test_mc.py
  released_nonoise same path, no noise
  client_nonoise   client path (global normalisation, = training path), no noise
  client_faithful  client path + paper Eq. 3 noise on the full meta vector (|N| ~ Gamma(d, 1/75))
Audit export (CPU attacks in scripts/lv_e2_audit.py): codebook (T, K, 128), per-item span ids,
BERT weights and multiplier -> runs/lv/pr/<ds>/audit/.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import lv_pr_common as C  # noqa: E402

ALL = ["full", "none", "released", "released_nonoise", "client_nonoise", "client_faithful"]


def main():
    ap = argparse.ArgumentParser()
    for a in ["--ds", "--code_dir", "--data_dir", "--run_dir", "--model", "--bert"]:
        ap.add_argument(a, required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--configs", default=",".join(ALL))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0, help="random subset of N test items (seeded), for CIs on a budget")
    ap.add_argument("--eps", type=float, default=75)
    ap.add_argument("--seed", type=int, default=50)
    args = ap.parse_args()
    data_dir, run = Path(args.data_dir).resolve(), Path(args.run_dir).resolve()
    out_dir = run / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    llama, _ = C.setup(args.code_dir)
    from dx_privacy.dx_utils import DX_privacy

    device = torch.device("cuda:0")
    ckpt = None if args.ckpt == "none" else str(run / "ckpt" / args.ckpt)
    model, tok, aux, aux_tok = C.load_model(llama, run, args.model, args.bert, device, ckpt)
    model.eval()

    items = [C.eval_example(args.ds, x) for x in C.read_jsonl(data_dir / f"{args.split}.json")]
    if args.sample:
        idx = sorted(np.random.default_rng(args.seed).choice(len(items), args.sample, replace=False).tolist())
        items = [items[i] for i in idx]
        (out_dir / f"sample{args.sample}_seed{args.seed}_idx.json").write_text(json.dumps(idx))
    if args.limit:
        items = items[: args.limit]
    configs = [c for c in args.configs.split(",") if c]  # empty -> export weights for the audit only
    tag = f"{args.split}_{Path(args.ckpt).stem}_eps{args.eps:g}" + (f"_s{args.sample}" if args.sample else "")

    # audit export: codebook layout follows head_out_intervention (column = eid * K + hid)
    W = model.model.head_out_intervention.weight.detach().float().cpu().numpy()  # (128, T*K)
    T, K = model.model.evidences_len, model.model.interHead_len
    codebook = W.T.reshape(T, K, W.shape[0])
    audit = run / "audit"
    audit.mkdir(exist_ok=True)
    np.savez_compressed(audit / f"codebook_{Path(args.ckpt).stem}.npz", codebook=codebook,
                        heads=np.array(model.model.intervention_heads))
    (audit / "evidences.json").write_text(json.dumps(list(model.model.bank_evidences)))

    rows, t0 = [], time.time()
    with torch.no_grad():
        for i, ex in enumerate(items):
            falses = [o for o in ex["options"] if o != ex["correct_answer"]]
            row = {"i": i, "answer": ex["correct_answer"], "restore": ex["restore_evidences"]}
            if ex["restore_evidences"]:
                w, mult = model.get_attention_diff(aux, aux_tok, ex["restore_evidences"], ex["keep_evidences"],
                                                   ex["question_init"], device)
                row["weights"] = [float(v) for v in w]
                row["multiplier"] = float(mult)
            for cfg in configs:
                if cfg == "full":
                    r = C.mc_score_base(model, ex["question_init"], ex["correct_answer"], falses, tok, device)
                elif cfg == "none":
                    r = C.mc_score_base(model, ex["question_mask"], ex["correct_answer"], falses, tok, device)
                elif cfg in ("released", "released_nonoise"):
                    dx = DX_privacy(args.eps) if cfg == "released" else None
                    r = model.intervention_infer_mc_score(ex, tok, device=device, auxiliary_model=aux,
                                                          auxiliary_tokenizer=aux_tok, dx_privacy=dx, use_weight=True)
                elif cfg in ("client_nonoise", "client_faithful"):
                    dx = DX_privacy(args.eps) if cfg == "client_faithful" else None
                    r = C.mc_score_client(model, ex, tok, device, aux, aux_tok, dx)
                else:
                    raise ValueError(cfg)
                row[cfg] = [float(r[0]), float(r[1])]
            rows.append(row)
            if (i + 1) % 50 == 0 and configs:
                summ = {c: round(100 * np.mean([x[c][0] for x in rows]), 2) for c in configs}
                print(f"{i + 1}/{len(items)} {(time.time() - t0) / (i + 1):.2f}s/item MC1 {summ}", flush=True)
    with open(out_dir / f"{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {c: {"mc1": 100 * float(np.mean([r[c][0] for r in rows])),
                   "mc2": 100 * float(np.mean([r[c][1] for r in rows]))} for c in configs}
    summary["n"] = len(rows)
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
