"""Score TempoMed instances under each evidence condition with vLLM.

For every (instance, condition) we read the next-token log-probabilities of the option
letters A-E and store the normalised distribution, so we can measure both accuracy and
how much probability mass stays on the outdated (prior-guideline) option.

Usage:
  python eval_mcq.py --model Qwen/Qwen3-8B --data conditions.jsonl --out results.jsonl \
      [--conditions closed,prior,current,both,rag,rag_latest] [--prompt plain|prefer_new]
      [--gpu-util 0.25] [--limit N]
"""
import argparse
import json
import math

from vllm import LLM, SamplingParams

LETTERS = "ABCDE"

SYSTEM = "You are a careful clinical expert answering board-style multiple-choice questions."
PREFER_NEW = (" When the provided evidence contains guidelines from different years, the more recent "
              "guideline supersedes the older one unless the question asks about a specific earlier year.")


def render_evidence(ev):
    if not ev:
        return ""
    blocks = [f"[Excerpt {i + 1}, {e['label']}]\n{e['text']}" if e.get('label') else
              f"[Guideline excerpt {i + 1}, published {e.get('year') or 'unknown year'}]\n{e['text']}" for i, e in enumerate(ev)]
    return "Evidence:\n" + "\n\n".join(blocks) + "\n\n"


def build_user(rec, cond):
    opts = "\n".join(f"{k}. {rec['options'][k]}" for k in LETTERS if k in rec["options"])
    if cond == "options_only":  # artifact control: no vignette, no evidence
        return (f"Question:\nWhich of the following is the most appropriate recommendation?\n\nOptions:\n{opts}\n\n"
                "Respond with only the letter of the single best option.")
    return (render_evidence(rec["evidence"][cond]) + f"Question:\n{rec['question']}\n\nOptions:\n{opts}\n\n"
            "Respond with only the letter of the single best option.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default="closed,prior,current,both,rag,rag_latest")
    ap.add_argument("--prompt", default="plain", choices=["plain", "prefer_new"])
    ap.add_argument("--gpu-util", type=float, default=0.25)
    ap.add_argument("--max-len", type=int, default=12288)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quant", default=None)
    ap.add_argument("--lora", default=None, help="path to a LoRA adapter")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.data)]
    if args.limit:
        keep = sorted({r["idx"] for r in recs})[: args.limit]
        recs = [r for r in recs if r["idx"] in set(keep)]
    conds = args.conditions.split(",")

    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_util, max_model_len=args.max_len,
              tensor_parallel_size=args.tp, enable_prefix_caching=True, trust_remote_code=True,
              quantization=args.quant, logprobs_mode="processed_logprobs",
              **({"enable_lora": True, "max_lora_rank": 64} if args.lora else {}))
    tokzr = llm.get_tokenizer()
    letter_ids = {}
    for L in LETTERS:
        ids = tokzr.encode(L, add_special_tokens=False)
        letter_ids[L] = ids[0]
    system = SYSTEM + (PREFER_NEW if args.prompt == "prefer_new" else "")

    prompts, meta, sps = [], [], []
    for r in recs:
        for c in conds:
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": build_user(r, c)}]
            kw = {"enable_thinking": False} if "qwen3" in args.model.lower() else {}
            p = tokzr.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
            prompts.append(p)
            meta.append((r, c))
            keys = [k for k in LETTERS if k in r["options"]]
            sps.append(SamplingParams(max_tokens=1, temperature=0.0, logprobs=len(keys),
                                      allowed_token_ids=[letter_ids[k] for k in keys]))

    if args.lora:
        from vllm.lora.request import LoRARequest
        outs = llm.generate(prompts, sps, lora_request=LoRARequest("adapter", 1, args.lora))
    else:
        outs = llm.generate(prompts, sps)

    with open(args.out, "w") as f:
        for (r, c), o in zip(meta, outs):
            lp = o.outputs[0].logprobs[0]
            raw = {L: (lp[t].logprob if t in lp else -1e9) for L, t in letter_ids.items() if L in r["options"]}
            m = max(raw.values())
            z = sum(math.exp(v - m) for v in raw.values())
            prob = {L: math.exp(v - m) / z for L, v in raw.items()}
            pred = max(prob, key=prob.get)
            f.write(json.dumps({
                "idx": r["idx"], "variant": r["variant"], "condition": c, "model": args.model + (f"+{args.lora}" if args.lora else ""),
                "prompt": args.prompt, "pred": pred, "pred_role": r["role"][pred], "gold": r["gold"],
                "correct": pred == r["gold"], "p_cur": prob[r["cur_letter"]], "p_prior": prob[r["prior_letter"]],
                "p_idk": prob.get("E", 0.0), "prob": prob,
                "rag_has_cur": r.get("rag_has_cur"), "rag_has_prior": r.get("rag_has_prior"),
                "year_current": r["year_current"], "year_prior": r["year_prior"],
            }) + "\n")
    print("wrote", len(meta))


if __name__ == "__main__":
    main()
