"""E6: LatentVault on D2 (Pri-MedQA) with real LLMs (Route A).

client: frozen small LM (default Qwen/Qwen3-0.6B) reads the FULL vignette -> mean-pooled last hidden state
        -> trainable MLP -> task projection -> VQ (K codes) -> code index k (the only private-derived message)
cloud:  frozen LLM (default Qwen/Qwen3.5-9B) reads [m soft tokens(k) ; MC prompt with the REDACTED vignette]
loss:   CE over the 4 option letters + lam * H_soft(k | answer letter)  (Proposition 2: = excess leakage for hard k)
Leakage evaluation on the 7 sensitive categories: base attacker (answer letter, TF-IDF of redacted text) vs + k.

    .venv/bin/python scripts/lv_d2_train.py --K 16 --lam 0.1 [--cloud Qwen/Qwen3.5-9B] [--epochs 3]
    .venv/bin/python scripts/lv_d2_train.py --smoke      # tiny random models on CPU, logic check only
-> reports/latentvault/e6_d2_<cloud>_K<K>_lam<lam>_s<seed>.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from privacy_llm.config import PROJECT_ROOT, REPORT_DIR  # noqa: E402
from privacy_llm.latent import lv  # noqa: E402

D2 = PROJECT_ROOT / "data" / "latent" / "d2"
CACHE = PROJECT_ROOT / "runs" / "lv" / "d2"
LETTERS = "ABCD"
PROMPT = ("The following is a multiple-choice question from a medical licensing exam. "
          "Answer with the letter of the correct option.\n\n{q}\n\n{opts}\nAnswer:")


def load(split, n=0):
    rows = [json.loads(line) for line in open(D2 / f"{split}.jsonl")]
    return rows[:n] if n else rows


def prompt(r, field="redacted"):
    return PROMPT.format(q=r[field], opts="\n".join(f"{L}. {o}" for L, o in zip(LETTERS, r["options"])))


def tiny_lm(vocab=200, hidden=32):
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=hidden, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=1024)
    return LlamaForCausalLM(cfg)


class CharTok:
    """Smoke-test tokenizer: bytes mod vocab."""
    pad_token_id = 0

    def __call__(self, texts, **kw):
        ids = [[3 + (b % 190) for b in t.encode()[:200]] for t in texts]
        L = max(map(len, ids))
        return {"input_ids": torch.tensor([[0] * (L - len(x)) + x for x in ids]),
                "attention_mask": torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in ids])}

    def encode(self, s, add_special_tokens=False):
        return [3 + (b % 190) for b in s.encode()][-1:]


@torch.no_grad()
def client_features(rows, model, tok, device, bs=16):
    feats = []
    for s in range(0, len(rows), bs):
        enc = tok([r["question"] for r in rows[s: s + bs]], return_tensors="pt", padding=True, truncation=True,
                  max_length=512) if not isinstance(tok, CharTok) else tok([r["question"] for r in rows[s: s + bs]])
        enc = {k: v.to(device) for k, v in enc.items()}
        h = model(**enc, output_hidden_states=True).hidden_states[-1].float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        feats.append(((h * m).sum(1) / m.sum(1)).cpu())
    return torch.cat(feats)


class Channel(nn.Module):
    def __init__(self, d_in, K, m, d_model, r=32):
        super().__init__()
        self.enc = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, 256), nn.GELU(), nn.Linear(256, 128))
        self.proj = lv.TaskProjection(128, r, 1)
        self.vq = lv.TaskVQ(1, K, 128)
        self.inject = lv.SoftTokenInjector(1, K, m, d_model)
        self.K = K

    def forward(self, f):
        task = torch.zeros(len(f), dtype=torch.long, device=f.device)
        onehot, probs, idx = self.vq(self.proj(self.enc(f), task), task)
        return self.inject(onehot, task), probs, idx


def cloud_letter_logits(cloud, tok, prompts, soft, letter_ids, device):
    """Left-padded batch of [soft ; prompt]; returns (B, 4) logits of the option letters at the last position."""
    enc = tok(prompts, return_tensors="pt", padding=True) if not isinstance(tok, CharTok) else tok(prompts)
    ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    emb = cloud.get_input_embeddings()(ids)
    if soft is not None:
        emb = torch.cat([soft.to(emb.dtype), emb], 1)
        mask = torch.cat([mask.new_ones(soft.shape[:2]), mask], 1)
    # left padding: real tokens end at the last position for every row (soft tokens sit right after the pads
    # only when soft is prepended before the pads, so move pads to the far left)
    if soft is not None:
        order = torch.argsort(mask, dim=1, stable=True)  # zeros (pads) first, keep relative order of ones
        emb = torch.gather(emb, 1, order.unsqueeze(-1).expand_as(emb))
        mask = torch.gather(mask, 1, order)
    out = cloud(inputs_embeds=emb, attention_mask=mask).logits[:, -1, :]
    return out[:, letter_ids].float()


def category_leakage(tr, te, k_tr, k_te):
    from sklearn.feature_extraction.text import TfidfVectorizer

    from privacy_llm.latent import leakage as L
    from privacy_llm.latent import medqa as M
    from privacy_llm.latent.attacks import probes

    cats = list(M.CATEGORIES)
    Ytr = np.array([[c in r["categories"] for c in cats] for r in tr], dtype=np.int8)
    Yte = np.array([[c in r["categories"] for c in cats] for r in te], dtype=np.int8)
    a_tr, av = probes.onehot([r["answer_idx"] for r in tr])
    a_te, _ = probes.onehot([r["answer_idx"] for r in te], av)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_tr, X_te = vec.fit_transform([r["redacted"] for r in tr]), vec.transform([r["redacted"] for r in te])
    base_tr, base_te = probes.hstack(a_tr, X_tr), probes.hstack(a_te, X_te)
    P_base = probes.multilabel_probe(base_tr, Ytr, base_te)
    k1, kv = probes.onehot(list(k_tr))
    k2, _ = probes.onehot(list(k_te), kv)
    P_lat = probes.multilabel_probe(probes.hstack(base_tr, k1), Ytr, probes.hstack(base_te, k2))
    gains = L.bits_gain(P_base, P_lat, Yte)
    keep = [j for j in range(len(cats)) if 0 < Yte[:, j].sum() < len(Yte)]
    return {"bits_lower": L.joint_lower_bound(gains), "bits_exposure": float(gains.sum()),
            "auc_base": L.micro_auc(P_base[:, keep], Yte[:, keep]), "auc_latent": L.micro_auc(P_lat[:, keep], Yte[:, keep])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--client", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--cloud", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gamma", type=float, default=0.0, help="codebook-usage bonus: subtract gamma*H(k) (marginal)")
    ap.add_argument("--gc", action="store_true", help="gradient checkpointing in the frozen cloud (memory)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cpu" if args.smoke else "cuda"

    n = 24 if args.smoke else 0
    tr, dev, te = load("train", n), load("dev", n), load("test", n)
    if args.smoke:
        ctok = tok = CharTok()
        client, cloud = tiny_lm().eval(), tiny_lm().eval()
        letter_ids = [10, 11, 12, 13]
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        ctok = AutoTokenizer.from_pretrained(args.client)
        ctok.padding_side = "right"
        client = AutoModelForCausalLM.from_pretrained(args.client, dtype=torch.bfloat16).to(device).eval()
        tok = AutoTokenizer.from_pretrained(args.cloud)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        cloud = AutoModelForCausalLM.from_pretrained(args.cloud, dtype=torch.bfloat16).to(device).eval()
        letter_ids = [tok.encode(" " + L, add_special_tokens=False)[-1] for L in LETTERS]
    for p in list(cloud.parameters()) + list(client.parameters()):
        p.requires_grad_(False)
    if args.gc and not args.smoke:
        cloud.config.use_cache = False
        cloud.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        cloud.train()  # checkpointing is active in train mode; the cloud has no dropout-sensitive layers we rely on

    CACHE.mkdir(parents=True, exist_ok=True)
    feats = {}
    for name, rows in (("train", tr), ("dev", dev), ("test", te)):
        path = CACHE / f"client_{args.client.split('/')[-1]}_{name}.pt"
        if path.exists() and not args.smoke:
            feats[name] = torch.load(path)
        else:
            feats[name] = client_features(rows, client, ctok, device)
            if not args.smoke:
                torch.save(feats[name], path)
    del client
    if device == "cuda":
        torch.cuda.empty_cache()

    d_model = cloud.get_input_embeddings().weight.shape[1]
    ch = Channel(feats["train"].shape[1], args.K, args.m, d_model).to(device)
    opt = torch.optim.AdamW(ch.parameters(), lr=args.lr, weight_decay=0.01)
    y = {s: torch.tensor([LETTERS.index(r["answer_idx"]) for r in rows]) for s, rows in (("train", tr), ("dev", dev), ("test", te))}
    prompts = {s: [prompt(r) for r in rows] for s, rows in (("train", tr), ("dev", dev), ("test", te))}
    t0, log = time.time(), []
    for ep in range(args.epochs):
        ch.train()
        lam_ep = args.lam * min(1.0, ep / max(1, args.epochs - 1)) if args.epochs > 1 else args.lam
        perm = torch.randperm(len(tr))
        for s in range(0, len(tr), args.bs):
            b = perm[s: s + args.bs]
            soft, probs, _ = ch(feats["train"][b].to(device))
            logits = cloud_letter_logits(cloud, tok, [prompts["train"][i] for i in b], soft, letter_ids, device)
            ce = F.cross_entropy(logits, y["train"][b].to(device))
            h = lv.soft_conditional_entropy(probs, y["train"][b].to(device))
            pm = probs.mean(0).clamp_min(1e-12)
            h_marg = -(pm * pm.log2()).sum()
            loss = ce + lam_ep * h - args.gamma * h_marg
            opt.zero_grad()
            loss.backward()
            opt.step()
            step = s // args.bs
            if step % 100 == 0:
                print(f"ep {ep} step {step}/{(len(tr) + args.bs - 1) // args.bs} ce {ce.item():.3f} H {h.item():.3f} "
                      f"| {(time.time() - t0) / 60:.1f} min", flush=True)
        acc, _ = evaluate(ch, cloud, tok, prompts["dev"], feats["dev"], y["dev"], letter_ids, device, args.bs)
        log.append({"epoch": ep, "dev_acc": acc, "lam": lam_ep, "min": (time.time() - t0) / 60})
        print(log[-1], flush=True)

    out = {"args": vars(args), "log": log}
    from privacy_llm.latent import leakage as L
    _, k_tr = evaluate(ch, cloud, tok, prompts["train"], feats["train"], y["train"], letter_ids, device, args.bs)
    hits, k_te = evaluate(ch, cloud, tok, prompts["test"], feats["test"], y["test"], letter_ids, device, args.bs,
                          per_item=True)
    hits = np.array(hits, dtype=float)
    src = np.array([r.get("source", "medqa") for r in te])
    out["test_acc"] = 100 * float(hits.mean())
    out["test_acc_medmcqa"] = 100 * float(hits[src == "medmcqa"].mean()) if (src == "medmcqa").any() else None
    out["test_hits"] = hits.astype(int).tolist()
    out["test_codes"] = k_te.tolist()
    out["H_upper_bits"] = L.conditional_entropy_bits(k_te.tolist(), y["test"].tolist())
    out["code_usage"] = int(len(set(k_te.tolist())))
    if not args.smoke:
        out["leakage"] = category_leakage(tr, te, k_tr.numpy(), k_te.numpy())
    name = f"e6_d2_{args.cloud.split('/')[-1]}_K{args.K}_lam{args.lam}{'_g' + str(args.gamma) if args.gamma else ''}_s{args.seed}{'_smoke' if args.smoke else ''}.json"
    (REPORT_DIR / "latentvault" / name).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("test_codes", "test_hits")}, indent=1))


@torch.no_grad()
def evaluate(ch, cloud, tok, prompts, feats, y, letter_ids, device, bs, per_item=False):
    ch.eval()
    hits, codes = [], []
    for s in range(0, len(prompts), bs):
        soft, _, idx = ch(feats[s: s + bs].to(device))
        logits = cloud_letter_logits(cloud, tok, prompts[s: s + bs], soft, letter_ids, device)
        hits += (logits.argmax(-1).cpu() == y[s: s + bs]).tolist()
        codes.append(idx.cpu())
    codes = torch.cat(codes)
    if per_item:
        return hits, codes
    return 100 * float(np.mean(hits)), codes


if __name__ == "__main__":
    main()
