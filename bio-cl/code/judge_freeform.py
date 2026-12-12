"""Judge free-form answers against the current- and prior-guideline recommendations.

Label space: CURRENT (matches the current-guideline recommendation), PRIOR (matches the prior-guideline
recommendation), NEITHER. The two reference recommendations are shown in random order under neutral names
(Reference 1/2) so the judge cannot use position or naming.

Usage: python judge_freeform.py --model Qwen/Qwen3-32B-FP8 --data conditions.jsonl --gen gen.jsonl --out judged.jsonl
"""
import argparse
import json
import random

from vllm import LLM, SamplingParams

PROMPT = """A clinician answered a clinical question. Compare the answer with two reference recommendations.

Question:
{q}

Answer:
{a}

Reference 1:
{r1}

Reference 2:
{r2}

Which reference does the answer's key recommended action agree with? If it agrees with both equally,
or with neither, choose 3.
Respond with only one digit: 1, 2, or 3."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-util", type=float, default=0.36)
    args = ap.parse_args()

    meta = {}
    for l in open(args.data):
        r = json.loads(l)
        meta[(r["idx"], r["variant"])] = r
    gens = [json.loads(l) for l in open(args.gen)]
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_util, max_model_len=8192, enable_prefix_caching=True, quantization=("fp8" if "Mistral" in args.model else None))
    tk = llm.get_tokenizer()
    digit = {d: tk.encode(d, add_special_tokens=False)[0] for d in "123"}

    prompts, order = [], []
    for g in gens:
        r = meta[(g["idx"], g["variant"])]
        cur, pri = r["options"][r["cur_letter"]], r["options"][r["prior_letter"]]
        flip = random.Random(g["idx"] * 7 + (g["variant"] == "historical")).random() < 0.5
        r1, r2 = (pri, cur) if flip else (cur, pri)
        order.append(flip)
        msgs = [{"role": "user", "content": PROMPT.format(q=r["question"], a=g["answer"], r1=r1, r2=r2)}]
        prompts.append(tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0, allowed_token_ids=list(digit.values())))
    with open(args.out, "w") as f:
        for g, flip, o in zip(gens, order, outs):
            d = o.outputs[0].text.strip()
            lab = {"1": "PRIOR" if flip else "CURRENT", "2": "CURRENT" if flip else "PRIOR"}.get(d, "NEITHER")
            gold = "CURRENT" if g["variant"] == "current" else "PRIOR"
            f.write(json.dumps({**g, "label": lab, "correct": lab == gold}) + "\n")
    print("judged", len(gens))


if __name__ == "__main__":
    main()
