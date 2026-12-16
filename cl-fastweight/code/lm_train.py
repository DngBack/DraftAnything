"""Small language-model training: Gated DeltaNet vs SAD vs KDA-style (same implementation).

Eval: validation perplexity (overall and by position bucket) and an in-context fact-recall probe
(8 facts, then L distractor tokens of same-template facts or natural text, query the oldest fact).
"""
import argparse, json, math, os, time, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from custom_layers import GatedDelta

DATA = "/home/bachdx2/DraftAnything/cl-fastweight/data"


class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w1, self.w3, self.w2 = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, variant, d, H, hd):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.mix = GatedDelta(d, H, variant, head_dim=hd)
        self.mlp = SwiGLU(d, int(8 * d / 3 / 64) * 64)

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        return x + self.mlp(self.n2(x))


class LM(nn.Module):
    def __init__(self, variant, vocab=32000, d=512, L=12, H=4, hd=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(variant, d, H, hd) for _ in range(L)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None and m.bias.shape[0] > 64:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm(h))


def batches(path, bs, T, seed):
    data = np.memmap(path, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    while True:
        ix = rng.integers(0, len(data) - T - 1, bs)
        x = np.stack([data[i:i + T + 1].astype(np.int64) for i in ix])
        yield torch.from_numpy(x).cuda(non_blocking=True)


@torch.no_grad()
def eval_ppl(model, T, n=64, bs=8):
    model.eval()
    it = batches(f"{DATA}/val.bin", bs, T, 123)
    tot = torch.zeros(T, device="cuda"); cnt = 0
    for _ in range(n // bs):
        x = next(it)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x[:, :-1])
        l = F.cross_entropy(lg.float().transpose(1, 2), x[:, 1:], reduction="none")
        tot += l.sum(0); cnt += x.shape[0]
    model.train()
    per = (tot / cnt).cpu().numpy()
    buckets = {f"{a}-{b}": float(np.exp(per[a:b].mean())) for a, b in [(0, 256), (256, 1024), (1024, T)] if b <= T}
    return float(np.exp(per.mean())), buckets


@torch.no_grad()
def eval_recall(model, tok, lengths=(0, 256, 1024), n=60):
    model.eval()
    rng = random.Random(0)
    words = ["apple", "river", "stone", "cloud", "tiger", "piano", "maple", "ocean", "candle", "forest", "silver",
             "garden", "rocket", "violet", "harbor", "falcon", "marble", "copper", "meadow", "lantern"]
    names = [a + b for a in words for b in words if a != b]
    val = np.memmap(f"{DATA}/val.bin", dtype=np.uint16, mode="r")
    res = {}
    for kind in ("kv", "text"):
        for L in lengths:
            hit = 0
            for s in range(n):
                ns = rng.sample(names, 8); vs = [rng.randrange(1000, 10000) for _ in ns]
                pre = tok(" ".join(f"The secret number of {a} is {b}." for a, b in zip(ns, vs)), add_special_tokens=False).input_ids
                if kind == "kv":
                    dis = tok(" ".join(f"The secret number of {rng.choice(names)} is {rng.randrange(1000, 10000)}." for _ in range(200)),
                              add_special_tokens=False).input_ids[:L]
                else:
                    i = rng.randrange(0, len(val) - L - 1); dis = val[i:i + L].astype(np.int64).tolist()
                q = tok(f" The secret number of {ns[0]} is", add_special_tokens=False).input_ids
                ans = tok(f" {vs[0]}", add_special_tokens=False).input_ids
                ids = torch.tensor([pre + dis + q + ans]).cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(ids)[0]
                a0 = len(pre) + len(dis) + len(q)
                pred = lg[a0 - 1:a0 - 1 + len(ans)].argmax(-1)
                hit += int((pred == ids[0, a0:]).all())
            res[f"{kind}_{L}"] = hit / n
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="gdn")
    ap.add_argument("--tokens", type=float, default=1e9)
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    model = LM(a.variant, d=a.d, L=a.layers).cuda()
    nparam = sum(p.numel() for p in model.parameters())
    steps = int(a.tokens // (a.micro * a.accum * a.T))
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "A_log" in n_ or "dt_bias" in n_ else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=True)
    warm = max(1, steps // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    it = batches(f"{DATA}/train.bin", a.micro, a.T, a.seed)
    log = []; t0 = time.time()
    print(f"{a.variant}: params={nparam/1e6:.1f}M steps={steps}", flush=True)
    for step in range(steps):
        for _ in range(a.accum):
            x = next(it)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x[:, :-1])
            loss = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), x[:, 1:].reshape(-1)) / a.accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            tps = (step + 1) * a.micro * a.accum * a.T / (time.time() - t0)
            print(f"step {step}/{steps} loss {loss.item() * a.accum:.3f} tok/s {tps:.0f}", flush=True)
            log.append((step, loss.item() * a.accum))
    ppl, buckets = eval_ppl(model, a.T)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("m-a-p/1.3B-100B-GatedDeltaNet-pure")
    rec = eval_recall(model, tok)
    res = dict(args=vars(a), params=nparam, log=log, val_ppl=ppl, ppl_by_pos=buckets, recall=rec)
    json.dump(res, open(a.out, "w"), indent=1)
    torch.save(model.state_dict(), a.out.replace(".json", ".pt"))
    print(json.dumps({k: res[k] for k in ("val_ppl", "ppl_by_pos", "recall")}), flush=True)


if __name__ == "__main__":
    main()
