"""LatentVault on the PrivacyRestore benchmarks (Pri-DDXPlus / Pri-NLICE / Pri-SLJA), head-to-head with PrivacyRestore.

client: frozen Qwen3-0.6B reads the FULL query -> mean-pooled hidden state -> trainable MLP -> K logits ->
        code k (Gumbel straight-through when training, argmax at test; optional K-ary randomized response)
cloud:  frozen Llama-2-7B-chat (bf16) gets [m soft tokens of k ; authors' MC prompt with the REDACTED query]
utility: the authors' MC1 (sum log-prob of each option appended to the prompt), so numbers are comparable to
        PrivacyRestore (Table 1) and to our E1/E2b runs.
loss:   CE over the 4 option scores + lam * H_soft(k | A) - gamma * H_soft(k)   (A = diagnosis / charge)
privacy: H_hat(k | A) upper bound (Proposition 2) and the audit's attacker: span recall of (A, redacted query, k)
        over (A, redacted query), with A = answer and, for DDXPlus, coarse A (organ system, urgency).

    .venv/bin/python scripts/lv_pri_train.py --ds ddxplus --K 16 --lam 0.0 --gamma 0.1
    .venv/bin/python scripts/lv_pri_train.py --ds ddxplus --K 1            # soft-prompt control (no private bits)
-> reports/latentvault/lvpri_<ds>_K<K>_lam<lam>_g<gamma>_s<seed>.json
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
from privacy_llm.latent import pri_data as P  # noqa: E402
from privacy_llm.latent.cloud import SYSTEM_BY_DATASET, format_ans, format_questions_mc  # noqa: E402

CACHE = PROJECT_ROOT / "runs" / "lv" / "pri"
CLOUD = "NousResearch/Llama-2-7b-chat-hf"
CLIENT = "Qwen/Qwen3-0.6B"


class Channel(nn.Module):
    """Client head (features -> K logits) and cloud embedding table (code -> m soft tokens)."""

    def __init__(self, d_in, K, m, d_model):
        super().__init__()
        self.head = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, 512), nn.GELU(), nn.Linear(512, K))
        # shared soft prompt + per-code residual (zero-init): with useless codes the channel falls back to the
        # soft-prompt control; code dropout keeps the shared prompt trained on all data
        self.base = nn.Parameter(torch.randn(m * d_model) * 0.02)
        self.table = nn.Parameter(torch.zeros(K, m * d_model))
        self.K, self.m, self.d = K, m, d_model
        self.code_dropout = 0.0

    def forward(self, f, train=True, rr_eps=float("inf"), fixed_idx=None):
        if fixed_idx is not None:
            idx = fixed_idx
            if not train and not math.isinf(rr_eps):
                idx = lv.kary_rr(idx, self.K, rr_eps)
            onehot = F.one_hot(idx, self.K).float()
            keep = onehot
            if train and self.code_dropout > 0:
                keep = onehot * (torch.rand(len(idx), 1, device=idx.device) > self.code_dropout).float()
            return (self.base + keep @ self.table).view(-1, self.m, self.d), onehot, idx
        logits = self.head(f)
        probs = F.softmax(logits, -1)
        if train:
            onehot = F.gumbel_softmax(logits, tau=1.0, hard=True)
            idx = onehot.argmax(-1)
        else:
            idx = logits.argmax(-1)
            if not math.isinf(rr_eps):
                idx = lv.kary_rr(idx, self.K, rr_eps)
            onehot = F.one_hot(idx, self.K).to(logits.dtype)
        soft = (self.base + onehot @ self.table).view(-1, self.m, self.d)
        return soft, probs, idx


@torch.no_grad()
def client_features(texts, device, bs=32):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CLIENT)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(CLIENT, dtype=torch.bfloat16).to(device).eval()
    out = []
    for s in range(0, len(texts), bs):
        enc = tok(texts[s: s + bs], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        h = model(**enc, output_hidden_states=True).hidden_states[-1].float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).cpu())
    del model
    torch.cuda.empty_cache()
    return torch.cat(out)


class OptionScorer:
    """Batched scoring of [soft ; prompt ; option] sequences: sum log-prob of the option tokens (authors' MC)."""

    def __init__(self, cloud, tok, device, system):
        self.cloud, self.tok, self.device, self.system = cloud, tok, device, system
        self.emb = cloud.get_input_embeddings()

    def scores(self, questions, options_list, soft):
        """questions: B strings; options_list: B lists of 4; soft: (B, m, d) or None. Returns (B, 4) scores."""
        seqs, plen, owner = [], [], []
        for b, (q, opts) in enumerate(zip(questions, options_list)):
            p_ids = self.tok(format_questions_mc(q, self.system)).input_ids  # BOS + prompt
            for o in opts:
                ids = self.tok(format_questions_mc(q, self.system) + format_ans(o)).input_ids
                seqs.append(ids)
                plen.append(len(p_ids))
                owner.append(b)
        m = soft.shape[1] if soft is not None else 0
        L = max(len(s) for s in seqs) + m
        ids = torch.zeros(len(seqs), L - m, dtype=torch.long)
        mask = torch.zeros(len(seqs), L, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s) + m] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        e = self.emb(ids)
        if soft is not None:  # insert soft tokens right after BOS
            st = soft[torch.tensor(owner, device=self.device)].to(e.dtype)
            e = torch.cat([e[:, :1], st, e[:, 1:]], 1)
        logp = self.cloud(inputs_embeds=e, attention_mask=mask).logits.float().log_softmax(-1)
        out = torch.zeros(len(seqs), device=self.device)
        for i, s in enumerate(seqs):
            pos = torch.arange(plen[i] - 1 + m, len(s) - 1 + m, device=self.device)
            tgt = torch.tensor(s[plen[i]:], device=self.device)
            out[i] = logp[i, pos, tgt].sum()
        n_opt = max(len(o) for o in options_list)  # a few items have fewer options: pad with -inf
        res = torch.full((len(questions), n_opt), -1e9, device=self.device)
        cnt = [0] * len(questions)
        for i, b in enumerate(owner):
            res[b, cnt[b]] = out[i]
            cnt[b] += 1
        return res


def mc1_from_scores(sc, correct_idx):
    return (sc.argmax(-1) == correct_idx).float()


def leakage(ds, tr_recs, te_recs, k_tr, k_te):
    """Excess span recall / bits of adding the code to an (A, redacted query) attacker; A = answer and coarse A."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    from privacy_llm.latent import ddxplus as DX
    from privacy_llm.latent import leakage as L
    from privacy_llm.latent.attacks import probes

    vocab = P.span_vocab(tr_recs, te_recs)
    Ytr, Yte = P.multi_hot(tr_recs, vocab), P.multi_hot(te_recs, vocab)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    Q_tr, Q_te = vec.fit_transform([r.redacted for r in tr_recs]), vec.transform([r.redacted for r in te_recs])
    k1, kv = probes.onehot(list(k_tr))
    k2, _ = probes.onehot(list(k_te), kv)
    tasks = {"answer": lambda a: a}
    if ds == "ddxplus":
        tasks.update({t: (lambda a, t=t: DX.coarse_label(a, t)) for t in ("sys", "urg")})
    out = {}
    for name, fn in tasks.items():
        a_tr, av = probes.onehot([fn(r.answer) for r in tr_recs])
        a_te, _ = probes.onehot([fn(r.answer) for r in te_recs], av)
        base_tr, base_te = probes.hstack(a_tr, Q_tr), probes.hstack(a_te, Q_te)
        P_base = probes.multilabel_probe(base_tr, Ytr, base_te)
        P_lat = probes.multilabel_probe(probes.hstack(base_tr, k1), Ytr, probes.hstack(base_te, k2))
        gains = L.bits_gain(P_base, P_lat, Yte)
        out[name] = {"base_recall": 100 * L.recall_at_true_k(P_base, Yte),
                     "latent_recall": 100 * L.recall_at_true_k(P_lat, Yte),
                     "excess_recall": 100 * (L.recall_at_true_k(P_lat, Yte) - L.recall_at_true_k(P_base, Yte)),
                     "bits_lower": L.joint_lower_bound(gains),
                     "H_upper_bits": L.conditional_entropy_bits(list(k_te), [fn(r.answer) for r in te_recs])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="ddxplus")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation (effective batch = bs * accum)")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n_train", type=int, default=0)
    ap.add_argument("--n_test", type=int, default=0)
    ap.add_argument("--rr_eps", type=float, default=float("inf"))
    ap.add_argument("--code_dropout", type=float, default=0.3)
    ap.add_argument("--table_wd", type=float, default=0.1, help="weight decay on the per-code residuals")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--codes", default="learned", choices=["learned", "kmeans"],
                    help="kmeans: code = fixed k-means cluster of the client features (no collapse); cloud learns the table")
    ap.add_argument("--cloud_text", default="redacted", choices=["redacted", "full"],
                    help="full = upper reference (the cloud sees the private spans)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    tr = P.load(args.ds, "train")
    dev = P.load(args.ds, "dev")[:300]
    te = P.load(args.ds, "test")
    if args.n_train:
        tr = tr[: args.n_train]
    if args.n_test:
        idx = sorted(np.random.default_rng(0).choice(len(te), args.n_test, replace=False).tolist())
        te = [te[i] for i in idx]

    CACHE.mkdir(parents=True, exist_ok=True)
    feats = {}
    for name, recs in (("train", tr), ("dev", dev), ("test", te)):
        path = CACHE / f"client_{args.ds}_{name}_{len(recs)}_{args.n_test}.pt"
        feats[name] = torch.load(path) if path.exists() else client_features([r.question for r in recs], device)
        torch.save(feats[name], path)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CLOUD)
    cloud = AutoModelForCausalLM.from_pretrained(CLOUD, dtype=torch.bfloat16).to(device)
    for p in cloud.parameters():
        p.requires_grad_(False)
    cloud.config.use_cache = False
    cloud.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cloud.train()
    scorer = OptionScorer(cloud, tok, device, SYSTEM_BY_DATASET[args.ds])
    d_model = cloud.get_input_embeddings().weight.shape[1]
    fixed = None
    if args.codes == "kmeans" and args.K > 1:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=args.K, n_init=4, random_state=args.seed).fit(feats["train"].numpy())
        fixed = {n: torch.tensor(km.predict(feats[n].numpy()), dtype=torch.long) for n in feats}
        print("kmeans cluster sizes", np.bincount(fixed["train"].numpy(), minlength=args.K).tolist(), flush=True)
    ch = Channel(feats["train"].shape[1], args.K, args.m, d_model).to(device)
    ch.code_dropout = args.code_dropout
    opt = torch.optim.AdamW([{"params": [p for n, p in ch.named_parameters() if n != "table"], "weight_decay": 0.01},
                             {"params": [ch.table], "weight_decay": args.table_wd}], lr=args.lr)
    ans = {}
    for name, recs in (("train", tr), ("dev", dev), ("test", te)):
        ans[name] = torch.tensor([list(r.options).index(r.answer) for r in recs])
    avocab = {a: i for i, a in enumerate(sorted({r.answer for r in tr + dev + te}))}
    a_tr = torch.tensor([avocab[r.answer] for r in tr])

    def text(r):
        return r.question if args.cloud_text == "full" else r.redacted

    def evaluate(recs, f, y, bs=4, rr=float("inf"), split=None):
        ch.eval()
        hits, codes = [], []
        with torch.no_grad():
            for s in range(0, len(recs), bs):
                fx = fixed[split][s: s + bs].to(device) if fixed is not None else None
                soft, _, idx = ch(f[s: s + bs].to(device), train=False, rr_eps=rr, fixed_idx=fx)
                sc = scorer.scores([text(r) for r in recs[s: s + bs]], [list(r.options) for r in recs[s: s + bs]], soft)
                hits += mc1_from_scores(sc, y[s: s + bs].to(device)).tolist()
                codes += idx.tolist()
        ch.train()
        return hits, codes

    total_steps = args.epochs * ((len(tr) + args.bs * args.accum - 1) // (args.bs * args.accum))
    from transformers import get_cosine_schedule_with_warmup
    sched = get_cosine_schedule_with_warmup(opt, max(1, total_steps // 20), total_steps)
    t0, log = time.time(), []
    for ep in range(args.epochs):
        lam_ep = args.lam * min(1.0, ep / max(1, args.epochs - 1)) if args.epochs > 1 else args.lam
        perm = torch.randperm(len(tr))
        for st in range(0, len(tr), args.bs):
            b = perm[st: st + args.bs]
            fx = fixed["train"][b].to(device) if fixed is not None else None
            soft, probs, _ = ch(feats["train"][b].to(device), train=True, fixed_idx=fx)
            sc = scorer.scores([text(tr[i]) for i in b], [list(tr[i].options) for i in b], soft)
            ce = F.cross_entropy(sc, ans["train"][b].to(device))
            h_cond = lv.soft_conditional_entropy(probs, a_tr[b].to(device))
            pm = probs.mean(0).clamp_min(1e-12)
            h_marg = -(pm * pm.log2()).sum()
            loss = (ce + lam_ep * h_cond - args.gamma * h_marg) / args.accum
            loss.backward()
            if (st // args.bs + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(ch.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            step = st // args.bs
            if step % 200 == 0:
                print(f"ep {ep} step {step}/{(len(tr) + args.bs - 1) // args.bs} ce {ce.item():.3f} "
                      f"H|A {h_cond.item():.2f} H {h_marg.item():.2f} | {(time.time() - t0) / 60:.1f} min", flush=True)
        hits, codes = evaluate(dev, feats["dev"], ans["dev"], split="dev")
        log.append({"epoch": ep, "dev_mc1": 100 * float(np.mean(hits)), "dev_codes": len(set(codes)),
                    "min": (time.time() - t0) / 60})
        print(log[-1], flush=True)
        if log[-1]["dev_mc1"] >= max(x["dev_mc1"] for x in log):  # model selection on dev (same for every method)
            best_state = {k: v.detach().clone() for k, v in ch.state_dict().items()}
    ch.load_state_dict(best_state)

    out = {"args": {k: (v if not (isinstance(v, float) and math.isinf(v)) else "inf") for k, v in vars(args).items()},
           "log": log, "n_test": len(te)}
    hits, k_te = evaluate(te, feats["test"], ans["test"], split="test")
    out["test_mc1"] = 100 * float(np.mean(hits))
    out["test_hits"] = hits
    out["code_usage"] = len(set(k_te))
    for eps in (4.0, 2.0, 1.0):  # local DP on the code index (Proposition 2)
        if args.K > 1:
            h_rr, _ = evaluate(te, feats["test"], ans["test"], rr=eps, split="test")
            out[f"test_mc1_rr{eps}"] = 100 * float(np.mean(h_rr))
    ch.eval()
    with torch.no_grad():  # codes depend on the client only: no cloud pass needed for the attacker's training set
        k_tr = fixed["train"].tolist() if fixed is not None else ch.head(feats["train"].to(device)).argmax(-1).tolist()
    out["leakage"] = leakage(args.ds, tr, te, k_tr, k_te)
    name = (f"lvpri3_{args.ds}_K{args.K}_lam{args.lam}_g{args.gamma}_{args.codes}"
            f"{'_full' if args.cloud_text == 'full' else ''}_res_s{args.seed}.json")
    (REPORT_DIR / "latentvault" / name).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "test_hits"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
