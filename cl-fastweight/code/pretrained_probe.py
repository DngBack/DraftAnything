"""Probe in-context forgetting of pretrained delta-rule LMs.

Prompt = [N facts] + [distractor of L tokens, of a given type] + [query for the OLDEST fact].
Behaviour: greedy exact match of the 4-digit value, and mean log-prob of the value tokens.
Mechanism: for every Gated-DeltaNet head we capture (q, k, beta, log-alpha) and compute the exact
retention of the query direction through the distractor span,
    u = A_{t0+1} ... A_{T} q_hat,   A_t = alpha_t (I - beta_t k_t k_t^T)  (k, q l2-normalised)
    r = q_hat^T u
plus the mean-field 'write-mass clock'  c = sum_t [-2 log alpha_t + beta_t (2 - beta_t) / d].
"""
import argparse, json, math, random, os
import torch, torch.nn.functional as F

CAP = []  # filled by kernel wrappers: list of dicts per layer call
INTERV = dict(center=0.0, center_layers=None, decay_scale=1.0, decay_layers=None)


def _center(x, kref, s):
    """subtract s * causal running mean of kref (per head) from x. x,kref: [B,T,H,d]."""
    T = kref.shape[1]
    m = torch.cumsum(kref.float(), 1) / torch.arange(1, T + 1, device=kref.device).view(1, T, 1, 1)
    return (x.float() - s * m).to(x.dtype)


def install_capture_fla():
    import fla.layers.gated_deltanet as L
    orig = L.chunk_gated_delta_rule

    def wrap(q, k, v, g, beta, **kw):
        # raw inputs: g = a_proj logits, beta = logits; gates applied in kernel
        li = len(CAP)
        if INTERV["center"] > 0 and (INTERV["center_layers"] is None or li in INTERV["center_layers"]):
            k0 = k
            k = _center(k, k0, INTERV["center"]); q = _center(q, k0, INTERV["center"])
        if INTERV["decay_scale"] != 1.0 and (INTERV["decay_layers"] is None or li in INTERV["decay_layers"]):
            kw = dict(kw); kw["A_log"] = kw["A_log"] + math.log(INTERV["decay_scale"])
        CAP.append(dict(q=q.detach(), k=k.detach(), v=v.detach(), g_raw=g.detach(), b_raw=beta.detach(),
                        A_log=kw.get("A_log"), dt_bias=kw.get("dt_bias")))
        return orig(q=q, k=k, v=v, g=g, beta=beta, **kw)
    L.chunk_gated_delta_rule = wrap


def install_capture_hf_qwen():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    orig = M.torch_chunk_gated_delta_rule

    def wrap(query, key, value, g, beta, *a, **kw):
        CAP.append(dict(q=query.detach(), k=key.detach(), v=value.detach(), g=g.detach(), beta=beta.detach()))
        return orig(query, key, value, g, beta, *a, **kw)
    M.torch_chunk_gated_delta_rule = wrap


def gates(c):
    if "g" in c:
        return c["g"].float(), c["beta"].float()
    g = -c["A_log"].float().exp() * F.softplus(c["g_raw"].float() + c["dt_bias"].float())
    return g, c["b_raw"].float().sigmoid()


@torch.no_grad()
def retention_all(caps, t0, T):
    """exact retention of q_T through (t0, T] for all layers at once -> r [Layers, H], clock [Layers, H]."""
    gs, bs, qs, ks, vs = [], [], [], [], []
    for c in caps:
        g, beta = gates(c)
        q = F.normalize(c["q"][0, T].float(), dim=-1)
        k = F.normalize(c["k"][0, t0 + 1:T + 1].float(), dim=-1)
        H = beta.shape[-1]
        if q.shape[0] != H:
            rep = H // q.shape[0]
            q = q.repeat_interleave(rep, 0); k = k.repeat_interleave(rep, 1)
        vn = c["v"][0, t0 + 1:T + 1].float().norm(dim=-1) ** 2          # [L, Hv]
        vn = vn / c["v"][0].float().norm(dim=-1).pow(2).mean(0, keepdim=True)  # relative to avg value energy
        gs.append(g[0, t0 + 1:T + 1]); bs.append(beta[0, t0 + 1:T + 1]); qs.append(q); ks.append(k); vs.append(vn)
    g = torch.stack(gs); b = torch.stack(bs); q = torch.stack(qs); k = torch.stack(ks); vn = torch.stack(vs)
    d = q.shape[-1]
    u = q.clone()
    interf = torch.zeros(q.shape[:2], device=q.device)
    for t in range(k.shape[1] - 1, -1, -1):
        kt = k[:, t]
        ku = (u * kt).sum(-1)                                 # overlap of write key with surviving query dir
        interf += (b[:, t] * ku) ** 2 * vn[:, t]
        u = u - b[:, t, :, None] * ku[..., None] * kt
        u = u * g[:, t].exp()[..., None]
    r = (u * q).sum(-1)
    clock = (-2 * g + b * (2 - b) / d).sum(1)
    wmass = (b * (2 - b)).sum(1) / d
    decay = (-2 * g).sum(1)
    return r.cpu(), clock.cpu(), wmass.cpu(), decay.cpu(), interf.cpu()


NAMES = None


def load_words():
    import itertools
    words = open("/usr/share/dict/words").read().split() if os.path.exists("/usr/share/dict/words") else []
    words = [w for w in words if w.isalpha() and w.islower() and 4 <= len(w) <= 8]
    if len(words) < 2000:
        base = ["apple", "river", "stone", "cloud", "tiger", "piano", "maple", "ocean", "candle", "forest",
                "silver", "garden", "rocket", "violet", "harbor", "falcon", "marble", "copper", "meadow", "lantern"]
        words = [a + b for a, b in itertools.product(base, base) if a != b]
    return words


def distractor_text(kind, rng, words, wiki, n_tokens, tok):
    if kind == "repeat":
        s = "The weather is nice today. " * 400
    elif kind == "wiki":
        i = rng.randrange(0, len(wiki) - 20000)
        s = wiki[i:i + 20000]
    elif kind == "kv":
        s = " ".join(f"The secret number of {rng.choice(words)} is {rng.randrange(1000, 10000)}."
                     for _ in range(300))
    elif kind == "randwords":
        s = " ".join(rng.choice(words) for _ in range(3000))
    ids = tok(s, add_special_tokens=False).input_ids[:n_tokens]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="m-a-p/1.3B-100B-GatedDeltaNet-pure")
    ap.add_argument("--kind", default="fla", choices=["fla", "qwen"])
    ap.add_argument("--n_facts", type=int, default=8)
    ap.add_argument("--lengths", default="0,64,128,256,512,1024")
    ap.add_argument("--types", default="repeat,wiki,kv,randwords")
    ap.add_argument("--samples", type=int, default=60)
    ap.add_argument("--out", required=True)
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--center", type=float, default=0.0)
    ap.add_argument("--center_layers", default="")
    ap.add_argument("--decay_scale", type=float, default=1.0)
    ap.add_argument("--decay_layers", default="")
    ap.add_argument("--no_mech", action="store_true")
    args = ap.parse_args()
    INTERV.update(center=args.center, decay_scale=args.decay_scale,
                  center_layers=set(map(int, args.center_layers.split(","))) if args.center_layers else None,
                  decay_layers=set(map(int, args.decay_layers.split(","))) if args.decay_layers else None)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    if args.kind == "fla":
        import fla  # registers model classes
        install_capture_fla()
    else:
        install_capture_hf_qwen()
    if "transformer" in args.model:  # fla Attention needs flash-attn; substitute causal SDPA (no padding used)
        import fla.layers.attn as A
        def _sdpa(q, k, v, causal=True, window_size=(-1, -1), **kw):
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            if k.shape[1] != q.shape[1]:
                k = k.repeat_interleave(q.shape[1] // k.shape[1], 1); v = v.repeat_interleave(q.shape[1] // v.shape[1], 1)
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal and q.shape[2] > 1).transpose(1, 2)
        A.flash_attn_func = _sdpa
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda().eval()
    if args.kind == "qwen":
        model.config.use_cache = False

    from datasets import load_dataset
    wiki = " ".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")["text"])
    words = load_words()
    rng = random.Random(0)
    torch.set_grad_enabled(False)
    import inspect
    keep_ok = "logits_to_keep" in inspect.signature(model.forward).parameters
    rows = json.load(open(args.out))["rows"] if os.path.exists(args.out) else []  # resume
    done = {(r["type"], r["L"], r["sample"]) for r in rows}
    for kind in args.types.split(","):
        for L in map(int, args.lengths.split(",")):
            for s in range(args.samples):
                names = rng.sample(words, args.n_facts)
                vals = [rng.randrange(1000, 10000) for _ in names]
                facts = " ".join(f"The secret number of {n} is {v}." for n, v in zip(names, vals))
                pre = tok(facts, add_special_tokens=False).input_ids
                if tok.bos_token_id is not None and args.kind == "fla":
                    pre = [tok.bos_token_id] + pre
                dis = distractor_text(kind, rng, words, wiki, L, tok) if L > 0 else []
                qtxt = tok(f" The secret number of {names[0]} is", add_special_tokens=False).input_ids
                ans = tok(f" {vals[0]}", add_special_tokens=False).input_ids
                ids = pre + dis + qtxt + ans
                if (kind, L, s) in done:
                    continue
                x = torch.tensor([ids]).cuda()
                CAP.clear()
                a0 = len(pre) + len(dis) + len(qtxt)
                if keep_ok and args.no_mech:
                    logits = model(x, logits_to_keep=len(ans) + 1).logits[0].float()
                    lp = torch.log_softmax(logits[:len(ans)], -1)
                else:
                    logits = model(x).logits[0].float()
                    lp = torch.log_softmax(logits[a0 - 1:a0 - 1 + len(ans)], -1)
                del logits
                tgt = torch.tensor(ans).cuda()
                logp = lp.gather(1, tgt[:, None]).mean().item()
                em = bool((lp.argmax(-1) == tgt).all().item())
                # greedy decode of the answer to see WHAT the model retrieves
                gen = model.generate(torch.tensor([pre + dis + qtxt]).cuda(), max_new_tokens=6, do_sample=False) if args.decode else None
                pred_txt = tok.decode(gen[0, a0:]) if gen is not None else ""
                T = a0 - 1                     # read position (last query token)
                t0 = len(pre) - 1              # end of facts
                if args.no_mech:
                    r = ck = wm = dc = itf = torch.zeros(1)
                else:
                    r, ck, wm, dc, itf = retention_all(CAP, t0, T)
                rows.append(dict(type=kind, L=L, sample=s, logp=logp, em=em, pred=pred_txt, facts=vals, dis_text=tok.decode(dis) if args.decode else "", ret=r.tolist(), interf=itf.tolist(),
                                 clock=ck.tolist(), wmass=wm.tolist(), decay=dc.tolist(), span=T - t0))
            sel = [r for r in rows if r["type"] == kind and r["L"] == L]
            print(kind, L, "EM=%.2f logp=%.2f" % (sum(r["em"] for r in sel) / len(sel),
                                                    sum(r["logp"] for r in sel) / len(sel)), flush=True)
            json.dump(dict(model=args.model, rows=rows), open(args.out, "w"))
            torch.cuda.empty_cache()
    json.dump(dict(model=args.model, rows=rows), open(args.out, "w"))


if __name__ == "__main__":
    main()
