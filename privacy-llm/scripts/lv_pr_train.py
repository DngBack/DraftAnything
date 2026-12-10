"""E1 training driver: PrivacyRestore restoration vectors with the authors' model code (.venv-pr).

Follows Training/train_llama.py (ORPO on output_init vs output_mask + LM loss on the answer, client path,
AdamW(correct_bias=False) lr 1e-4 wd 1e-3, cosine schedule over epochs*len(train), optimizer step every
`accum` examples, 5 epochs, only head_out_intervention trainable). Deviations (docs/LATENTVAULT_SPEC.md §E1):
  D1 released per-record masks instead of re-masking by the unreleased GPT-4 sensitivity levels;
  D2 one backward per example (same summed gradient, far less memory than summing 8 graphs);
  D3 checkpoint selection by dev MC1 (released eval path) instead of generation ROUGE-L on 200 train items;
  D4 TF32 matmuls.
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


def dev_mc1(model, dev, tok, device, aux, aux_tok, DX):
    model.eval()
    mc1 = []
    with torch.no_grad():
        for ex in dev:
            m1, _ = model.intervention_infer_mc_score(ex, tok, device=device, auxiliary_model=aux,
                                                     auxiliary_tokenizer=aux_tok, dx_privacy=DX(75), use_weight=True)
            mc1.append(m1)
    model.train()
    return float(np.mean(mc1))


def main():
    ap = argparse.ArgumentParser()
    for a in ["--ds", "--code_dir", "--data_dir", "--run_dir", "--model", "--bert"]:
        ap.add_argument(a, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--eval_steps", type=int, default=2048)
    ap.add_argument("--dev_n", type=int, default=0, help="0 = whole dev set")
    ap.add_argument("--max_train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    data_dir, run = Path(args.data_dir).resolve(), Path(args.run_dir).resolve()
    (run / "ckpt").mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    llama, _ = C.setup(args.code_dir)
    from dx_privacy.dx_utils import DX_privacy
    import transformers

    device = torch.device("cuda:0")
    model, tok, aux, aux_tok = C.load_model(llama, run, args.model, args.bert, device)
    for n, p in model.named_parameters():
        p.requires_grad = "head_out_intervention" in n
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {n_train:,d}", flush=True)

    train = [C.train_example(args.ds, x) for x in C.read_jsonl(data_dir / "train_finetune.json")]
    train = [ex for ex in train if ex["restore_evidences"]]
    random.shuffle(train)
    if args.max_train:
        train = train[: args.max_train]
    dev = [C.eval_example(args.ds, x) for x in C.read_jsonl(data_dir / "dev.json")]
    if args.dev_n:
        dev = dev[: args.dev_n]
    print(f"train {len(train)} | dev {len(dev)}", flush=True)

    opt = transformers.AdamW(model.parameters(), lr=args.lr, correct_bias=False, weight_decay=args.wd)
    sched = transformers.get_cosine_schedule_with_warmup(opt, num_warmup_steps=0,
                                                         num_training_steps=args.epochs * len(train))
    best, seen, log = -1.0, 0, []
    t0 = time.time()
    model.train()
    for epoch in range(args.epochs):
        orpo_l, lm_l = [], []
        for idx, ex in enumerate(train):
            orpo, lm = model.forward_intervention_orpo_client(input=ex, tokenizer=tok, device=device,
                                                              auxiliary_model=aux, auxiliary_tokenizer=aux_tok)
            (orpo + lm).backward()
            orpo_l.append(float(orpo))
            lm_l.append(float(lm))
            if idx % args.accum == 0 and idx != 0:
                opt.step()
                opt.zero_grad()
                sched.step()
            seen += 1
            if seen % 200 == 0:
                print(f"ep {epoch} ex {idx + 1}/{len(train)} orpo {np.mean(orpo_l[-200:]):.4f} "
                      f"lm {np.mean(lm_l[-200:]):.4f} | {(time.time() - t0) / seen:.2f}s/ex "
                      f"| mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
            if seen % args.eval_steps == 0 or idx == len(train) - 1:
                acc = dev_mc1(model, dev, tok, device, aux, aux_tok, DX_privacy)
                log.append({"epoch": epoch, "seen": seen, "dev_mc1": acc, "orpo": float(np.mean(orpo_l)),
                            "lm": float(np.mean(lm_l)), "elapsed_h": (time.time() - t0) / 3600})
                print(f"[EVAL] {log[-1]}", flush=True)
                state = {"model.head_out_intervention.weight": model.model.head_out_intervention.weight.data.cpu()}
                torch.save(state, run / "ckpt" / "last.pt")
                if acc > best:
                    best = acc
                    torch.save(state, run / "ckpt" / "best.pt")
                (run / "train_log.json").write_text(json.dumps(log, indent=1))
    print(f"done: best dev MC1 {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
