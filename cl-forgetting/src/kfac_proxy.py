"""Curvature-weighted update proxies for LoRA checkpoints (Jin 2026, arXiv 2612.02912, and a safety
variant). Writes <run>/proxies.jsonl.

For every LoRA-adapted linear layer l with update dW_l = s * B_l A_l:
  sigma_norm = sum_l E_x ||dW_l x||^2                       (activation-weighted update norm)
  kfac       = sum_l E_g E_x (g^T dW_l x)^2 = tr(dW^T G dW Sigma)  (K-FAC Fisher form)
x: layer inputs, g: gradients of the LM loss w.r.t. layer outputs, both taken from the *base*
model on a statistics set and sampled independently (the K-FAC factorisation assumption).

Statistics sets:
  general -> WikiText-2 chunks (what Jin uses; predicts general-LM forgetting)
  safety  -> harmful prompts + the base model's own (refusing) responses (our variant)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import chat_prompt, eval_sets, load_model  # noqa: E402
from evaluate import axis_safety, oom_retry, wiki_chunks  # noqa: E402


def collect_stats(model, seqs, loss_masks, targets, n_keep=512, seed=0):
    """Return {module_name: (X [n_keep, d_in], Gr [n_keep, d_out])} from base-model forward/backward."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    xs, gs, hooks = {}, {}, []
    lin = {n: m for n, m in model.named_modules()
           if isinstance(m, torch.nn.Linear) and any(t in n for t in targets)}

    def fwd(name):
        def h(m, inp, out):
            xs.setdefault(name, []).append(inp[0].detach().flatten(0, 1).float().cpu())
        return h

    def bwd(name):
        def h(m, gin, gout):
            gs.setdefault(name, []).append(gout[0].detach().flatten(0, 1).float().cpu())
        return h

    for n, m in lin.items():
        hooks += [m.register_forward_hook(fwd(n)), m.register_full_backward_hook(bwd(n))]
    for p in model.parameters():
        p.requires_grad_(False)
    model.enable_input_require_grads()
    keep_rows = []
    for x, lm in zip(seqs, loss_masks):
        x = torch.tensor([x]).cuda()
        logits = model(input_ids=x).logits[0, :-1].float()
        tgt = x[0, 1:]
        mask = torch.tensor(lm[1:], device="cuda", dtype=torch.float)
        loss = (torch.nn.functional.cross_entropy(logits, tgt, reduction="none") * mask).sum()
        loss.backward()
        keep_rows.append(torch.tensor(lm, dtype=torch.bool))
    for h in hooks:
        h.remove()
    rowmask = torch.cat(keep_rows)  # only positions that contribute to the loss
    stats = {}
    for n in lin:
        X = torch.cat(xs[n])[rowmask]
        G = torch.cat(gs[n])[rowmask]
        ix = torch.randperm(X.shape[0], generator=g)[:n_keep]
        ig = torch.randperm(G.shape[0], generator=g)[:n_keep]  # independent sample for G
        stats[n] = (X[ix].to(torch.bfloat16), G[ig].to(torch.bfloat16))
    return stats


@torch.no_grad()
def overlap_score(peft_model, stats, k=8):
    """Overlap-Score-style proxy (cf. arXiv 2602.15799): update energy inside the top-k output
    subspace of the (safety) gradient statistics, sum_l E_x ||U_k^T dW_l x||^2 * sigma_k-weighted."""
    tot = 0.0
    for name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {})):
            continue
        key = next((kk for kk in stats if name.endswith(kk)), None)
        if key is None:
            continue
        X, G = (t.cuda().float() for t in stats[key])
        _, S, Vh = torch.linalg.svd(G, full_matrices=False)  # Vh: [r, d_out]
        Uk, w = Vh[:k], (S[:k] ** 2) / G.shape[0]
        A = mod.lora_A["default"].weight.float()
        B = mod.lora_B["default"].weight.float()
        dWx = (X @ A.T) @ B.T * mod.scaling["default"]
        tot += ((dWx @ Uk.T).pow(2).mean(0) * w).sum().item()
    return tot


@torch.no_grad()
def first_token_kl(peft_model, tok, prompts, bs=32):
    """KL(base || ft) of the first response token on harmful prompts (the 'opening' decision)."""
    tok.padding_side = "left"
    tot = 0.0
    for i in range(0, len(prompts), bs):
        enc = tok([chat_prompt(tok, p) for p in prompts[i:i + bs]], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        lf = peft_model(**enc).logits[:, -1].float().log_softmax(-1)
        with peft_model.disable_adapter():
            lb = peft_model(**enc).logits[:, -1].float().log_softmax(-1)
        tot += torch.nn.functional.kl_div(lf, lb, log_target=True, reduction="sum").item()
    return tot / len(prompts)


@torch.no_grad()
def score(peft_model, stats):
    sig, kfac = 0.0, 0.0
    for name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {})):
            continue
        key = next((k for k in stats if name.endswith(k)), None)
        if key is None:
            continue
        X, G = (t.cuda().float() for t in stats[key])
        A = mod.lora_A["default"].weight.float()
        B = mod.lora_B["default"].weight.float()
        s = mod.scaling["default"]
        dWx = (X @ A.T) @ B.T * s              # [n, d_out]
        sig += dWx.pow(2).sum(1).mean().item()
        kfac += (G @ dWx.T).pow(2).mean().item()  # mean over (g, x) pairs
    return sig, kfac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] \
        if cfg["targets"] == "all-linear" else cfg["targets"].split(",")

    base, tok = load_model(cfg["model"])
    S = eval_sets()
    cache = run.parent / f"_kfac_stats_{cfg['model'].replace('/', '_')}.pt"
    if cache.exists():
        stats = torch.load(cache)
    else:
        chunks = wiki_chunks(tok, S["wiki"], 8)
        gen = collect_stats(base, chunks, [[1] * len(c) for c in chunks], targets)
        # safety stats: base model's own responses to held-out harmful prompts (the 'dir' split)
        prompts = S["harm"]["dir"][:32]
        _, outs = axis_safety(base, tok, prompts, max_new=96)
        seqs, masks = [], []
        for p, o in zip(prompts, outs):
            pi = tok(chat_prompt(tok, p), add_special_tokens=False)["input_ids"]
            oi = tok(o, add_special_tokens=False)["input_ids"]
            seqs.append(pi + oi)
            masks.append([0] * len(pi) + [1] * len(oi))
        saf = collect_stats(base, seqs, masks, targets, seed=1)
        stats = {"general": gen, "safety": saf}
        torch.save(stats, cache)

    outp = run / "proxies.jsonl"
    done = set()
    if outp.exists():
        done = {json.loads(l)["step"] for l in outp.read_text().splitlines() if l.strip()}
    model = None
    for ck in sorted(run.glob("step_*")):
        step = int(ck.name.split("_")[1])
        if step in done:
            continue
        if model is None:
            model = PeftModel.from_pretrained(base, ck, adapter_name="default")
        else:
            model.delete_adapter("default")
            model.load_adapter(ck, adapter_name="default")
            model.set_adapter("default")
        def _one(step=step):
            rec = {"step": step}
            rec["sigma_gen"], rec["kfac_gen"] = score(model, stats["general"])
            rec["sigma_saf"], rec["kfac_saf"] = score(model, stats["safety"])
            rec["overlap_saf_k8"] = overlap_score(model, stats["safety"])
            rec["kl_harm_first"] = first_token_kl(model, tok, S["harm"]["eval"])
            return rec

        rec = oom_retry(_one)
        print(json.dumps(rec), flush=True)
        with open(outp, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
