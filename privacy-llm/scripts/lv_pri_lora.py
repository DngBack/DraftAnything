"""LatentVault-LoRA: the client's discrete code is sent as a text token; the cloud (Llama-2-7B-chat) is adapted
with LoRA, which optimizes far more stably than soft prompts. Control = the same LoRA on the redacted query only.

client: frozen Qwen3-0.6B features of the full query -> fixed k-means code k in {0..K-1} (label-free, task-agnostic)
cloud:  "Patient profile code: C<k>." + redacted query, authors' MC1 scoring; LoRA r=8 on q,k,v,o
privacy: at most log2 K bits per query; H_hat(k|A); attacker excess over (A, redacted query); K-ary RR at test

    .venv/bin/python scripts/lv_pri_lora.py --ds ddxplus --K 4 --seed 0
    .venv/bin/python scripts/lv_pri_lora.py --ds ddxplus --K 1 --seed 0      # control (no code)
-> reports/latentvault/lvlora_<ds>_K<K>_s<seed>.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import lv_pri_train as T  # noqa: E402
from privacy_llm.config import REPORT_DIR  # noqa: E402
from privacy_llm.latent import lv  # noqa: E402
from privacy_llm.latent import pri_data as P  # noqa: E402
from privacy_llm.latent.cloud import SYSTEM_BY_DATASET  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="ddxplus")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--redact_all", action="store_true",
                    help="every symptom/antecedent is private: the cloud sees only age and sex (DDXPlus)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    tr, dev, te = P.load(args.ds, "train"), P.load(args.ds, "dev")[:300], P.load(args.ds, "test")

    T.CACHE.mkdir(parents=True, exist_ok=True)
    feats = {}
    for name, recs in (("train", tr), ("dev", dev), ("test", te)):
        path = T.CACHE / f"client_{args.ds}_{name}_{len(recs)}_0.pt"
        feats[name] = torch.load(path) if path.exists() else T.client_features([r.question for r in recs], device)
        torch.save(feats[name], path)
    if args.K > 1:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=args.K, n_init=4, random_state=args.seed).fit(feats["train"].numpy())
        codes = {n: km.predict(feats[n].numpy()).astype(int) for n in feats}
    else:
        codes = {n: np.zeros(len(feats[n]), dtype=int) for n in feats}

    def public(r):
        if not args.redact_all:
            return r.redacted
        sex = "man" if r.sex == "M" else "woman"
        return f"A {r.age}-year-old {sex} presents with some symptoms. What is the likely diagnosis?"

    def text(r, k):
        return (f"Patient profile code: C{k}. " if args.K > 1 else "") + public(r)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained(T.CLOUD)
    base = AutoModelForCausalLM.from_pretrained(T.CLOUD, dtype=torch.bfloat16).to(device)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05,
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    model.train()
    scorer = T.OptionScorer(model, tok, device, SYSTEM_BY_DATASET[args.ds])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total = args.epochs * ((len(tr) + args.bs * args.accum - 1) // (args.bs * args.accum))
    sched = get_cosine_schedule_with_warmup(opt, max(1, total // 20), total)
    ans = {n: torch.tensor([list(r.options).index(r.answer) for r in recs]) for n, recs in (("train", tr), ("dev", dev), ("test", te))}

    def evaluate(recs, split, rr=float("inf")):
        model.eval()
        ks = torch.tensor(codes[split])
        if not math.isinf(rr) and args.K > 1:
            ks = lv.kary_rr(ks, args.K, rr)
        hits = []
        with torch.no_grad():
            for s in range(0, len(recs), args.bs):
                sc = scorer.scores([text(r, int(k)) for r, k in zip(recs[s: s + args.bs], ks[s: s + args.bs])],
                                   [list(r.options) for r in recs[s: s + args.bs]], None)
                hits += (sc.argmax(-1).cpu() == ans[split][s: s + args.bs]).float().tolist()
        model.train()
        return hits

    t0, log, best, best_state = time.time(), [], -1.0, None
    for ep in range(args.epochs):
        perm = torch.randperm(len(tr))
        for st in range(0, len(tr), args.bs):
            b = perm[st: st + args.bs]
            sc = scorer.scores([text(tr[i], codes["train"][i]) for i in b], [list(tr[i].options) for i in b], None)
            loss = F.cross_entropy(sc, ans["train"][b].to(device)) / args.accum
            loss.backward()
            if (st // args.bs + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            if (st // args.bs) % 300 == 0:
                print(f"ep {ep} step {st // args.bs} loss {loss.item() * args.accum:.3f} | {(time.time() - t0) / 60:.1f} min", flush=True)
            if (st // args.bs + 1) % 740 == 0 or st + args.bs >= len(tr):  # dev check twice per epoch
                d = 100 * float(np.mean(evaluate(dev, "dev")))
                log.append({"epoch": ep, "step": st // args.bs, "dev_mc1": d, "min": (time.time() - t0) / 60})
                print(log[-1], flush=True)
                if d > best:
                    best = d
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k}
    model.load_state_dict(best_state, strict=False)

    out = {"args": vars(args), "log": log, "best_dev": best}
    hits = evaluate(te, "test")
    out["test_mc1"], out["test_hits"] = 100 * float(np.mean(hits)), hits
    for eps in (4.0, 2.0, 1.0):
        if args.K > 1:
            out[f"test_mc1_rr{eps}"] = 100 * float(np.mean(evaluate(te, "test", rr=eps)))
    out["leakage"] = T.leakage(args.ds, tr, te, codes["train"].tolist(), codes["test"].tolist()) if args.K > 1 else {}
    (REPORT_DIR / "latentvault" / f"lvlora_{args.ds}{'_all' if args.redact_all else ''}_K{args.K}_s{args.seed}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "test_hits"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
