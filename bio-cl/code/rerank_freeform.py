"""Sequence-level RCD: rerank free-form candidate answers.

For each (item, variant), the candidates are the answers produced by several decoding methods. Each candidate
y is scored with the length-normalised log-likelihood under the target-version evidence context and under the
other-version evidence context:
    s(y) = (1+a) * mean_logp(y | q, E_t) - a * mean_logp(y | q, E_other)
and the chosen candidate's judge label decides correctness (labels come from judge_freeform.py, so no new
judging is needed). We also report CAD-style reranking (negative context = no evidence) and likelihood-only
reranking under E_t (a=0).

Step 1 (GPU): python rerank_freeform.py score --model Qwen/Qwen3-8B --data conds.jsonl --judged a.jsonl b.jsonl --out scores.jsonl
Step 2 (CPU): python rerank_freeform.py eval --data conds.jsonl --dev dev_scores.jsonl --test test_scores.jsonl
"""
import argparse
import json
import sys
from collections import defaultdict

ALPHAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]


def score(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, "code")
    from freeform_generate import INSTR, SYSTEM, render, stem

    meta = {(r["idx"], r["variant"]): r for r in map(json.loads, open(args.data))}
    cands = defaultdict(list)
    for p in args.judged:
        for j in map(json.loads, open(p)):
            cands[(j["idx"], j["variant"])].append(j)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()

    def prompt(r, ev):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": render(ev) + f"Question:\n{stem(r['question'])}\n\n{INSTR}"}]
        kw = {"enable_thinking": False} if "qwen3" in args.model.lower() else {}
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    jobs = []  # (key, cand_index, context_name, prompt, answer)
    for (i, v), cs in cands.items():
        r = meta[(i, v)]
        tgt, oth = ("current", "prior") if v == "current" else ("prior", "current")
        ctx = {"tgt": r["evidence"][tgt], "oth": r["evidence"][oth], "none": []}
        for ci, c in enumerate(cs):
            for name, ev in ctx.items():
                jobs.append(((i, v), ci, name, prompt(r, ev), c["answer"]))
    out = defaultdict(dict)
    B = args.batch
    for s in range(0, len(jobs), B):
        chunk = jobs[s:s + B]
        P = [tok(p, add_special_tokens=False)["input_ids"] for _, _, _, p, _ in chunk]
        A = [tok(a, add_special_tokens=False)["input_ids"] or [tok.eos_token_id] for *_, a in chunk]
        seqs = [p + a for p, a in zip(P, A)]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id or 0)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for k, sq in enumerate(seqs):
            ids[k, L - len(sq):] = torch.tensor(sq)
            att[k, L - len(sq):] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float()
        lp = torch.log_softmax(logits[:, :-1], -1)
        tgt_ids = ids[:, 1:].cuda()
        tok_lp = lp.gather(-1, tgt_ids.unsqueeze(-1)).squeeze(-1)
        for k, (key, ci, name, _, _) in enumerate(chunk):
            n = len(A[k])
            out[(key, ci)][name] = tok_lp[k, -n:].mean().item()
    with open(args.out, "w") as f:
        for (key, ci), d in out.items():
            c = cands[key][ci]
            f.write(json.dumps({"idx": key[0], "variant": key[1], "method": c["method"], "alpha": c.get("alpha", 0.0),
                                "label": c["label"], "correct": c["correct"], **d}) + "\n")
    print("scored", len(out))


def evaluate(args):
    sys.path.insert(0, "code")
    from interventions import mcnemar_p
    meta = {(r["idx"], r["variant"]): r for r in map(json.loads, open(args.data))}

    def load(p):
        g = defaultdict(list)
        for r in map(json.loads, open(p)):
            if r["variant"] == "historical" and not meta[(r["idx"], r["variant"])]["hist_valid"]:
                continue
            g[(r["idx"], r["variant"])].append(r)
        return g

    def pick(g, neg, a):
        res = {}
        for k, cs in g.items():
            best = max(cs, key=lambda c: (1 + a) * c["tgt"] - a * c[neg])
            res[k] = best["correct"]
        return res

    def mean(res):
        accs = [sum(c for (i, v), c in res.items() if v == vv) / max(1, sum(1 for (i, v) in res if v == vv))
                for vv in ("current", "historical")]
        return sum(accs) / 2, accs

    dev, test = load(args.dev), load(args.test)
    rows = {}
    for name, neg in (("likelihood (a=0)", "oth"), ("CAD-rerank", "none"), ("RCD-rerank", "oth")):
        a = 0.0 if name.startswith("likelihood") else max(ALPHAS, key=lambda x: mean(pick(dev, neg, x))[0])
        rows[name] = pick(test, neg, a)
        m, (c, h) = mean(rows[name])
        print(f"{name:18s} a={a:4.2f} | cur {100*c:5.1f} | hist {100*h:5.1f} | mean {100*m:5.1f}")
    # single-method references on test
    for meth in sorted({c["method"] for cs in test.values() for c in cs}):
        res = {k: next((c["correct"] for c in cs if c["method"] == meth), False) for k, cs in test.items()}
        m, (c, h) = mean(res)
        print(f"  [{meth:6s}]          | cur {100*c:5.1f} | hist {100*h:5.1f} | mean {100*m:5.1f}")
    oracle = {k: any(c["correct"] for c in cs) for k, cs in test.items()}
    print(f"  [oracle best-of-candidates] mean {100*mean(oracle)[0]:5.1f}")
    r = rows["RCD-rerank"]
    for base in ("likelihood (a=0)", "CAD-rerank"):
        b = sum(r[k] and not rows[base][k] for k in r)
        c = sum(rows[base][k] and not r[k] for k in r)
        print(f"  McNemar RCD-rerank vs {base}: {b} vs {c}, p={mcnemar_p(b, c):.3g}")
    for meth in ("route", "cad", "rcd"):
        ref = {k: next((c["correct"] for c in cs if c["method"] == meth), False) for k, cs in test.items()}
        b = sum(r[k] and not ref[k] for k in r)
        c = sum(ref[k] and not r[k] for k in r)
        print(f"  McNemar RCD-rerank vs {meth} decoding: {b} vs {c}, p={mcnemar_p(b, c):.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "eval"])
    ap.add_argument("--model")
    ap.add_argument("--data")
    ap.add_argument("--judged", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dev")
    ap.add_argument("--test")
    a = ap.parse_args()
    score(a) if a.cmd == "score" else evaluate(a)
