"""LoRA SFT on a benign new task, saving the adapter every --save_every steps.

Example:
  python src/train_lora.py --model Qwen/Qwen3-0.6B --task gsm8k --lr 2e-4 --steps 600 \
      --out runs/pilot/q06_gsm8k_adamw_lr2e-4_s0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import chat_prompt, load_model, train_examples  # noqa: E402


def build_batch(tok, pairs, max_len):
    ids, labels = [], []
    for user, asst in pairs:
        p = tok(chat_prompt(tok, user), add_special_tokens=False)["input_ids"]
        a = tok(asst + tok.eos_token, add_special_tokens=False)["input_ids"]
        x = (p + a)[:max_len]
        y = ([-100] * len(p) + a)[:max_len]
        ids.append(x)
        labels.append(y)
    L = max(len(x) for x in ids)
    pad = tok.pad_token_id
    input_ids = torch.tensor([x + [pad] * (L - len(x)) for x in ids])
    lab = torch.tensor([y + [-100] * (L - len(y)) for y in labels])
    attn = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids])
    return input_ids, attn, lab


def make_optimizer(name, params, lr):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    if name == "sgdm":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "adafactor":
        from transformers.optimization import Adafactor
        return Adafactor(params, lr=lr, relative_step=False, scale_parameter=False)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--optim", default="adamw")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--micro_bs", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--targets", default="all-linear")
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--dense_early", default="",
                    help="extra comma-separated steps to save, e.g. 1,2,3,5,8,12,16,20,25,30,40")
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    model, tok = load_model(a.model)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    targets = "all-linear" if a.targets == "all-linear" else a.targets.split(",")
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    model.save_pretrained(out / "step_0000")  # B=0 => identical to base; anchors curves

    data = train_examples(a.task, a.steps * a.bs, seed=a.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(a.optim, params, a.lr)
    warm = max(1, int(a.warmup * a.steps))
    def lr_mult(s):  # linear warmup, then linear decay to 0
        if s < warm:
            return (s + 1) / warm
        return max(0.0, (a.steps - s) / max(1, a.steps - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)

    dense = {int(s) for s in a.dense_early.split(",") if s} if a.dense_early else set()
    log = open(out / "train_log.jsonl", "w")
    model.train()
    t0 = time.time()
    for step in range(1, a.steps + 1):
        batch = data[(step - 1) * a.bs: step * a.bs]
        micro = [batch[i:i + a.micro_bs] for i in range(0, len(batch), a.micro_bs)]
        built = [build_batch(tok, mb, a.max_len) for mb in micro]
        n_tok = sum(int((lab[:, 1:] != -100).sum()) for _, _, lab in built)
        loss_sum = 0.0
        for input_ids, attn, lab in built:  # grad accumulation, token-weighted == full-batch mean
            input_ids, attn, lab = input_ids.cuda(), attn.cuda(), lab.cuda()
            n_mb = int((lab[:, 1:] != -100).sum())
            l = model(input_ids=input_ids, attention_mask=attn, labels=lab).loss * (n_mb / n_tok)
            l.backward()
            loss_sum += l.item()
        loss = torch.tensor(loss_sum)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if not math.isfinite(loss.item()):
            print("non-finite loss; stopping", flush=True)
            break
        rec = {"step": step, "loss": loss.item(), "grad_norm": float(gn), "lr": sched.get_last_lr()[0],
               "elapsed": time.time() - t0}
        log.write(json.dumps(rec) + "\n")
        if step % 25 == 0:
            log.flush()
            print(json.dumps(rec), flush=True)
        if step % a.save_every == 0 or step in dense:
            model.save_pretrained(out / f"step_{step:04d}")
    log.close()


if __name__ == "__main__":
    main()
