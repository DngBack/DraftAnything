"""Judge whether the oracle evidence actually supports the target recommendation.

For each TempoMed item we ask a judge model two yes/no questions:
  cur_supported   : do the CURRENT-guideline passages state/imply the current-guideline option?
  prior_supported : do the PRIOR-guideline passages state/imply the prior-guideline option?
The P(yes) is stored. Items with both supports form the "answerable" subset on which the
integration error is measured.

Usage: python judge_support.py --model Qwen/Qwen3-32B-FP8 --data conditions.jsonl --out support.jsonl
"""
import argparse
import json
import math

from vllm import LLM, SamplingParams

PROMPT = """You will see excerpts from a clinical practice guideline and one candidate recommendation.
Decide whether the excerpts explicitly state, or clearly and directly imply, the candidate recommendation
(its key action, population and conditions). Do not use outside knowledge.

Excerpts:
{ev}

Candidate recommendation:
{opt}

Answer with only "Yes" or "No"."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-util", type=float, default=0.3)
    ap.add_argument("--tp", type=int, default=1)
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.data)]
    recs = [r for r in recs if r["variant"] == "current"]
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_util, max_model_len=12288,
              tensor_parallel_size=args.tp, enable_prefix_caching=True)
    tk = llm.get_tokenizer()
    yes, no = tk.encode("Yes", add_special_tokens=False)[0], tk.encode("No", add_special_tokens=False)[0]

    prompts, meta = [], []
    for r in recs:
        for kind, cond, letter in (("cur_supported", "current", r["cur_letter"]), ("prior_supported", "prior", r["prior_letter"])):
            ev = "\n\n".join(e["text"] for e in r["evidence"][cond]) or "(no excerpts)"
            msgs = [{"role": "user", "content": PROMPT.format(ev=ev, opt=r["options"][letter])}]
            kw = {"enable_thinking": False} if "qwen3" in args.model.lower() else {}
            prompts.append(tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw))
            meta.append((r["idx"], kind))
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0, logprobs=5, allowed_token_ids=[yes, no]))
    res = {}
    for (idx, kind), o in zip(meta, outs):
        lp = o.outputs[0].logprobs[0]
        ly, ln = (lp[yes].logprob if yes in lp else -1e9), (lp[no].logprob if no in lp else -1e9)
        d = max(min(ln - ly, 50.0), -50.0)
        res.setdefault(idx, {"idx": idx})[kind] = 1 / (1 + math.exp(d))
    with open(args.out, "w") as f:
        for v in res.values():
            f.write(json.dumps(v) + "\n")
    cs = sum(v["cur_supported"] >= 0.5 for v in res.values())
    ps = sum(v["prior_supported"] >= 0.5 for v in res.values())
    both = sum(v["cur_supported"] >= 0.5 and v["prior_supported"] >= 0.5 for v in res.values())
    print(f"items {len(res)} cur_supported {cs} prior_supported {ps} both {both}")


if __name__ == "__main__":
    main()
