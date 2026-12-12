"""Score TempoMed / DriftMed instances with an OpenAI chat model, in the same output format as eval_mcq.py.

Uses the same system prompt and user message as eval_mcq.py. The answer is restricted to the option letters with
logit_bias (+100 on each letter, which leaves their relative probabilities unchanged), max_tokens=1, temperature 0,
and top_logprobs=20. The API omits letters whose probability is negligible; these are floored at FLOOR before
renormalising, and the number of floored letters is stored per record (n_floored).

Resumable: records already in --out are skipped. Stops before exceeding --budget-usd (estimated from the token
counts the API reports and the prices given on the command line).

The API key is read from the OPENAI_API_KEY environment variable.

Usage: OPENAI_API_KEY=... python eval_openai.py --model gpt-4.1 --data conditions.jsonl --out res.jsonl \
          --conditions options_only,closed,prior,current,both [--split test] [--budget-usd 30] [--workers 16]
"""
import argparse
import hashlib
import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import tiktoken
from openai import OpenAI

SYSTEM = "You are a careful clinical expert answering board-style multiple-choice questions."
LETTERS = "ABCDE"
FLOOR = 1e-12


def render_evidence(ev):  # identical to eval_mcq.py
    if not ev:
        return ""
    blocks = [f"[Guideline excerpt {i + 1}, published {e.get('year') or 'unknown year'}]\n{e['text']}" for i, e in enumerate(ev)]
    return "Evidence:\n" + "\n\n".join(blocks) + "\n\n"


def build_user(rec, cond):  # identical to eval_mcq.py
    opts = "\n".join(f"{k}. {rec['options'][k]}" for k in LETTERS if k in rec["options"])
    if cond == "options_only":
        return (f"Question:\nWhich of the following is the most appropriate recommendation?\n\nOptions:\n{opts}\n\n"
                "Respond with only the letter of the single best option.")
    return (render_evidence(rec["evidence"][cond]) + f"Question:\n{rec['question']}\n\nOptions:\n{opts}\n\n"
            "Respond with only the letter of the single best option.")


def split_of(pmid):
    return "dev" if int(hashlib.md5(pmid.encode()).hexdigest(), 16) % 3 == 0 else "test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4.1")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--split", default="all")
    ap.add_argument("--budget-usd", type=float, required=True)
    ap.add_argument("--price-in", type=float, default=2.0, help="USD per 1M input tokens")
    ap.add_argument("--price-cached", type=float, default=0.5, help="USD per 1M cached input tokens")
    ap.add_argument("--price-out", type=float, default=8.0, help="USD per 1M output tokens")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    enc = tiktoken.encoding_for_model(args.model) if args.model.startswith("gpt-4o") else tiktoken.get_encoding("o200k_base")
    letter_id = {L: enc.encode(L) for L in LETTERS}
    assert all(len(v) == 1 for v in letter_id.values()), letter_id
    letter_id = {L: v[0] for L, v in letter_id.items()}

    recs = [json.loads(l) for l in open(args.data)]
    if args.split != "all":
        recs = [r for r in recs if split_of(r.get("pmid_current", str(r["idx"]))) == args.split]
    conds = args.conditions.split(",")
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            r = json.loads(l)
            done.add((str(r["idx"]), r["variant"], r["condition"]))
    jobs = [(r, c) for r in recs for c in conds if (str(r["idx"]), r["variant"], c) not in done]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"{len(jobs)} requests to send ({len(done)} already done)")

    client = OpenAI()
    lock = threading.Lock()
    usage = {"in": 0, "cached": 0, "out": 0}
    stop = threading.Event()

    def cost():
        return ((usage["in"] - usage["cached"]) * args.price_in + usage["cached"] * args.price_cached
                + usage["out"] * args.price_out) / 1e6

    def run(r, c):
        if stop.is_set():
            return None
        keys = [k for k in LETTERS if k in r["options"]]
        resp = client.chat.completions.create(
            model=args.model, temperature=0, max_tokens=1, logprobs=True, top_logprobs=20,
            logit_bias={str(letter_id[k]): 100 for k in keys},
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_user(r, c)}])
        top = {t.token: t.logprob for t in resp.choices[0].logprobs.content[0].top_logprobs}
        raw = {k: top.get(k) for k in keys}
        n_floored = sum(v is None for v in raw.values())
        raw = {k: (v if v is not None else math.log(FLOOR)) for k, v in raw.items()}
        m = max(raw.values())
        z = sum(math.exp(v - m) for v in raw.values())
        prob = {k: math.exp(v - m) / z for k, v in raw.items()}
        pred = max(prob, key=prob.get)
        u = resp.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        rec = {
            "idx": r["idx"], "variant": r["variant"], "condition": c, "model": args.model, "prompt": "plain",
            "pred": pred, "pred_role": r["role"][pred], "gold": r["gold"], "correct": pred == r["gold"],
            "p_cur": prob[r["cur_letter"]], "p_prior": prob[r["prior_letter"]], "p_idk": prob.get("E", 0.0),
            "prob": prob, "n_floored": n_floored, "api_output": resp.choices[0].message.content,
            "rag_has_cur": r.get("rag_has_cur"), "rag_has_prior": r.get("rag_has_prior"),
            "year_current": r.get("year_current"), "year_prior": r.get("year_prior"),
        }
        return rec, u.prompt_tokens, cached, u.completion_tokens

    n = 0
    with open(args.out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run, r, c) for r, c in jobs]
        for fu in as_completed(futs):
            try:
                res = fu.result()
            except Exception as e:  # keep going; failed records are retried on the next (resumed) run
                print("error:", repr(e)[:200])
                continue
            if res is None:
                continue
            rec, pin, pc, pout = res
            with lock:
                usage["in"] += pin
                usage["cached"] += pc
                usage["out"] += pout
                f.write(json.dumps(rec) + "\n")
                n += 1
                if n % 500 == 0:
                    f.flush()
                    print(f"{n} done, est. cost ${cost():.2f}", flush=True)
                if cost() >= args.budget_usd and not stop.is_set():
                    print(f"budget reached (${cost():.2f}); stopping", flush=True)
                    stop.set()
                    for x in futs:
                        x.cancel()
    print(f"wrote {n}; tokens in {usage['in']} (cached {usage['cached']}) out {usage['out']}; est. cost ${cost():.2f}")


if __name__ == "__main__":
    main()
