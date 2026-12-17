"""LoRA SFT on source-swap examples; loss on the answer letter only. Run from bio-cl:
  python code/train/train_lora.py --model Qwen/Qwen3-8B --data data/train/swap_train.jsonl --out results/train/qwen3_8b_swap
  --filter-mapping original   trains the no-swap control on the same items.
"""
import argparse
import json
import math
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--filter-mapping', default=None)
    ap.add_argument('--epochs', type=float, default=2)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--match-steps', type=int, default=0, help='train exactly this many optimizer steps (compute matching)')
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = [json.loads(l) for l in open(args.data)]
    if args.filter_mapping:
        rows = [r for r in rows if r['mapping'] == args.filter_mapping]
    tok = AutoTokenizer.from_pretrained(args.model)
    kw = {'enable_thinking': False} if 'qwen3' in args.model.lower() else {}
    ex = []
    for r in rows:
        prompt = tok.apply_chat_template(r['messages'][:2], tokenize=False, add_generation_prompt=True, **kw)
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        a_id = tok.encode(r['messages'][2]['content'], add_special_tokens=False)[0]
        ex.append((p_ids, a_id))
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map='cuda:0')
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type='CAUSAL_LM',
                     target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
    model = get_peft_model(model, cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    steps = args.match_steps or math.ceil(len(ex) * args.epochs / args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / steps))
    order = []
    model.train()
    for step in range(steps):
        if len(order) < args.batch:
            order += random.sample(range(len(ex)), len(ex))
        batch, order = order[:args.batch], order[args.batch:]
        opt.zero_grad()
        tot = 0.0
        for k in batch:
            p_ids, a_id = ex[k]
            ids = torch.tensor([p_ids], device='cuda:0')
            logits = model(input_ids=ids).logits[0, -1].float()
            loss = torch.nn.functional.cross_entropy(logits[None], torch.tensor([a_id], device='cuda:0')) / len(batch)
            loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0:
            print(f'step {step}/{steps} loss {tot:.4f}', flush=True)
    model.save_pretrained(args.out)
    json.dump(vars(args) | {'n_examples': len(ex), 'steps': steps}, open(f'{args.out}/train_args.json', 'w'), indent=1)
    print('saved', args.out)


if __name__ == '__main__':
    main()
