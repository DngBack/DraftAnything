"""Segmented Associative Recall (SAR): train small recurrent models, measure in-context
retention (old, untouched keys), plasticity (newest keys) and update (overwritten keys).

Sequence:  [seg_1 pairs] [seg_2 pairs] ... [seg_S pairs] SEP  (Q k v)*n_q
A fraction `lam` of each later segment's keys re-uses keys from earlier segments with a NEW value
(conflict); the rest are fresh keys. Target for a query is the latest value of that key.
"""
import argparse, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F

PAD, Q, SEP = 0, 1, 2


class Task:
    def __init__(self, n_keys=1024, n_vals=1024):
        self.nk, self.nv = n_keys, n_vals
        self.k0, self.v0 = 3, 3 + n_keys
        self.vocab = 3 + n_keys + n_vals

    @torch.no_grad()
    def batch(self, B, n_seg, n_pair, lam, n_q, device, gen=None):
        """returns tokens [B, T], targets [B, T] (-100 = ignore), meta (age, overwritten) per query."""
        lam_t = torch.full((B,), float(lam), device=device) if not torch.is_tensor(lam) else lam
        perm = torch.argsort(torch.rand(B, self.nk, device=device, generator=gen), dim=1)
        keys = torch.zeros(B, n_seg, n_pair, dtype=torch.long, device=device)
        fresh_ptr = 0
        keys[:, 0] = perm[:, :n_pair]; fresh_ptr = n_pair
        n_reuse = (lam_t * n_pair).round().long()                         # per-sample
        for s in range(1, n_seg):
            fresh = perm[:, fresh_ptr:fresh_ptr + n_pair]; fresh_ptr += n_pair
            prev = keys[:, :s].reshape(B, -1)
            idx = torch.argsort(torch.rand(B, prev.shape[1], device=device, generator=gen), 1)[:, :n_pair]
            reuse = prev.gather(1, idx)
            mask = torch.arange(n_pair, device=device)[None] < n_reuse[:, None]
            seg = torch.where(mask, reuse, fresh)
            seg = seg.gather(1, torch.argsort(torch.rand(B, n_pair, device=device, generator=gen), 1))
            keys[:, s] = seg
        vals = torch.randint(0, self.nv, (B, n_seg, n_pair), device=device, generator=gen)
        flatk, flatv = keys.reshape(B, -1), vals.reshape(B, -1)
        P = flatk.shape[1]
        # latest value + age (segment index of last write) + #writes per key, via scatter in order
        latest = torch.full((B, self.nk), -1, dtype=torch.long, device=device)
        lastseg = torch.full((B, self.nk), -1, dtype=torch.long, device=device)
        nwrite = torch.zeros(B, self.nk, dtype=torch.long, device=device)
        lastpos = torch.full((B, self.nk), -1, dtype=torch.long, device=device)
        posid = torch.arange(n_seg * n_pair, device=device)[None].expand(B, -1)
        segid = torch.arange(n_seg, device=device).repeat_interleave(n_pair)[None].expand(B, -1)
        for p in range(P):  # small loop over positions (P <= 512)
            latest.scatter_(1, flatk[:, p:p + 1], flatv[:, p:p + 1])
            lastseg.scatter_(1, flatk[:, p:p + 1], segid[:, p:p + 1])
            nwrite.scatter_add_(1, flatk[:, p:p + 1], torch.ones_like(flatk[:, p:p + 1]))
            lastpos.scatter_(1, flatk[:, p:p + 1], posid[:, p:p + 1])
        # queries: sample from keys present
        qidx = torch.randint(0, P, (B, n_q), device=device, generator=gen)
        qk = flatk.gather(1, qidx)
        qv = latest.gather(1, qk)
        age = (n_seg - 1) - lastseg.gather(1, qk)        # 0 = newest segment
        over = nwrite.gather(1, qk) > 1
        pairs = torch.stack([flatk + self.k0, flatv + self.v0], -1).reshape(B, -1)
        qs = torch.stack([torch.full_like(qk, Q), qk + self.k0, qv + self.v0], -1).reshape(B, -1)
        tok = torch.cat([pairs, torch.full((B, 1), SEP, device=device, dtype=torch.long), qs], 1)
        tgt = torch.full_like(tok, -100)
        qpos = pairs.shape[1] + 1 + torch.arange(n_q, device=device) * 3 + 1   # position of key token
        tgt[:, qpos] = qv + self.v0
        lag = (P - 1) - lastpos.gather(1, qk)             # intervening pairs after the last write
        return tok, tgt, dict(age=age, over=over, qpos=qpos, lag=lag)


HD, EV = 0, 1.0


def make_mixer(kind, d, H, layer_idx):
    import fla.layers as L
    hd = HD or d // H
    if kind == "attn":
        return L.Attention(hidden_size=d, num_heads=H, layer_idx=layer_idx)
    if kind == "linear":
        return L.LinearAttention(hidden_size=d, num_heads=H, feature_map="identity", norm_q=True, norm_k=True,
                                 layer_idx=layer_idx)
    if kind == "deltanet":
        return L.DeltaNet(hidden_size=d, num_heads=H, expand_k=hd * H / d, expand_v=EV * hd * H / d, layer_idx=layer_idx)
    if kind == "gdn":
        return L.GatedDeltaNet(hidden_size=d, num_heads=H, head_dim=hd, expand_v=EV, layer_idx=layer_idx)
    if kind == "kda":
        return L.KimiDeltaAttention(hidden_size=d, num_heads=H, head_dim=hd, expand_v=1, layer_idx=layer_idx)
    if kind == "gdn2":
        return L.GatedDeltaNet2(hidden_size=d, num_heads=H, head_dim=hd, expand_v=1, layer_idx=layer_idx)
    if kind == "mesa":
        return L.MesaNet(hidden_size=d, num_heads=H, head_dim=hd, layer_idx=layer_idx)
    if kind == "mamba2":
        return L.Mamba2(hidden_size=d, num_heads=H, head_dim=hd, layer_idx=layer_idx)
    if kind.startswith("custom"):
        from custom_layers import make_custom
        return make_custom(kind, d, H, layer_idx)
    raise ValueError(kind)


class Block(nn.Module):
    def __init__(self, kind, d, H, i):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.mix = make_mixer(kind, d, H, i)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        o = self.mix(self.n1(x))
        o = o[0] if isinstance(o, tuple) else o
        x = x + o
        return x + self.mlp(self.n2(x))


class Model(nn.Module):
    def __init__(self, kind, vocab, d=128, H=2, n_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(kind, d, H, i) for i in range(n_layers)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, tok):
        x = self.emb(tok)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


def evaluate(model, task, cfg, device, n_batches=8):
    model.eval()
    g = torch.Generator(device=device).manual_seed(1234)
    out = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for lam in cfg["eval_lams"]:
            for n_seg in cfg["eval_segs"]:
                acc_age, cnt_age, acc_over, cnt_over = {}, {}, [0, 0], [0, 0]
                for _ in range(n_batches):
                    tok, tgt, meta = task.batch(128, n_seg, cfg["n_pair"], lam, cfg["n_q"], device, g)
                    pred = model(tok).argmax(-1)
                    corr = (pred[:, meta["qpos"]] == tgt[:, meta["qpos"]])
                    for a in range(n_seg):
                        m = (meta["age"] == a) & (~meta["over"])
                        acc_age[a] = acc_age.get(a, 0) + corr[m].sum().item(); cnt_age[a] = cnt_age.get(a, 0) + m.sum().item()
                    m = meta["over"]
                    acc_over[0] += corr[m].sum().item(); acc_over[1] += m.sum().item()
                out[f"lam{lam}_seg{n_seg}"] = dict(
                    age_acc={a: acc_age[a] / max(1, cnt_age[a]) for a in acc_age},
                    over_acc=acc_over[0] / max(1, acc_over[1]))
    model.train()
    return out


def evaluate_span(model, task, device, P_list=(64, 128, 256), n_batches=8, n_q=64):
    model.eval()
    g = torch.Generator(device=device).manual_seed(4321)
    out = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for P in P_list:
            hit = torch.zeros(P, device=device); cnt = torch.zeros(P, device=device)
            for _ in range(n_batches):
                tok, tgt, meta = task.batch(64, 1, P, 0.0, n_q, device, g)
                pred = model(tok).argmax(-1)
                corr = (pred[:, meta["qpos"]] == tgt[:, meta["qpos"]]).float()
                hit.index_add_(0, meta["lag"].flatten(), corr.flatten())
                cnt.index_add_(0, meta["lag"].flatten(), torch.ones_like(corr.flatten()))
            out[P] = (hit / cnt.clamp(min=1)).tolist()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="gdn")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--H", type=int, default=2)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--n_pair", type=int, default=32)
    ap.add_argument("--n_seg", type=int, default=4)
    ap.add_argument("--n_q", type=int, default=48)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="sar", choices=["sar", "span"])
    ap.add_argument("--head_dim", type=int, default=0)
    ap.add_argument("--expand_v", type=float, default=1.0)
    ap.add_argument("--P_max", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    global HD, EV
    HD, EV = a.head_dim, a.expand_v
    dev = "cuda"
    task = Task()
    model = Model(a.kind, task.vocab, a.d, a.H, a.layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    cfg = dict(n_pair=a.n_pair, n_q=a.n_q, eval_lams=[0.0, 0.25, 0.5, 0.75], eval_segs=[2, 4, 8])
    t0 = time.time(); log = []
    for step in range(1, a.steps + 1):
        if a.mode == "span":
            P = int(torch.randint(16, a.P_max + 1, (1,)).item())
            tok, tgt, _ = task.batch(a.bs, 1, P, 0.0, a.n_q, dev)
        else:
            lam = torch.rand(a.bs, device=dev) * 0.8
            n_seg = int(torch.randint(1, a.n_seg + 1, (1,)).item())
            tok, tgt, _ = task.batch(a.bs, n_seg, a.n_pair, lam, a.n_q, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tok)
        loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), tgt.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 1000 == 0:
            print(f"{a.kind} step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
            log.append((step, loss.item()))
    res = evaluate_span(model, task, dev, P_list=(64, 128, 256, 512)) if a.mode == "span" else evaluate(model, task, cfg, dev)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(args=vars(a), log=log, eval=res,
                   params=sum(p.numel() for p in model.parameters())), open(a.out, "w"))
    torch.save(model.state_dict(), a.out.replace(".json", ".pt"))
    if a.mode == "span":
        for P, accs in res.items():
            import numpy as np
            acc = np.array(accs); bins = [0, 8, 16, 32, 64, 128, 256, 512]
            print(P, " ".join(f"[{lo},{hi}):{acc[lo:min(hi, P)].mean():.2f}" for lo, hi in zip(bins[:-1], bins[1:]) if lo < P))
    else:
        print(json.dumps(res["lam0.0_seg4"]), json.dumps(res["lam0.5_seg4"]))


if __name__ == "__main__":
    main()
