"""Free-form (no options shown) generation with token-level contrastive decoding.

Methods:
  closed : no evidence
  route  : evidence of the target version only
  both   : both versions' evidence
  cad    : token-level (1+a) log p(.|target ev) - a log p(.|no ev)        [Shi et al. 2024]
  rcd    : token-level (1+a) log p(.|target ev) - a log p(.|other-ver ev) [proposed]
Contrastive methods use the adaptive plausibility constraint of Li et al. (2023): only tokens with
p(.|target ev) >= beta * max p(.|target ev) are eligible.

Implementation: for contrastive methods each item is run as a pair of rows (positive, negative) in one
batch; a logits processor computes the contrast per pair and forces both rows to the chosen token, so the
two rows share the same continuation under greedy decoding.

Usage: python freeform_generate.py --model Qwen/Qwen3-8B --data conditions.jsonl --out gen.jsonl \
          --methods closed,route,both,cad,rcd --alpha 1.0 --beta 0.1 [--limit N] [--split test]
"""
import argparse
import json

from splits import record_split, guideline_components

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

SYSTEM = "You are a careful clinical expert."
INSTR = ("Answer the question with the specific recommended clinical action in 2-4 sentences. "
         "Do not list alternatives.")


def render(ev):
    if not ev:
        return ""
    return "Evidence:\n" + "\n\n".join(
        f"[Guideline excerpt {i + 1}, published {e.get('year') or 'unknown year'}]\n{e['text']}" for i, e in enumerate(ev)) + "\n\n"


def stem(q):
    # TempoMed questions end with a lead-in like "...which of the following ... is most appropriate?"
    return q.replace("which of the following", "what").replace("Which of the following", "What")


class PairContrast(LogitsProcessor):
    def __init__(self, alpha, beta):
        self.a, self.b = alpha, beta

    def __call__(self, input_ids, scores):
        lp = torch.log_softmax(scores.float(), dim=-1)
        pos, neg = lp[0::2], lp[1::2]
        s = (1 + self.a) * pos - self.a * neg
        thresh = pos.max(dim=-1, keepdim=True).values + torch.log(torch.tensor(self.b, device=pos.device))
        s = s.masked_fill(pos < thresh, float("-inf"))
        choice = s.argmax(dim=-1)
        out = torch.full_like(scores, float("-inf"))
        idx = torch.arange(choice.shape[0], device=scores.device)
        out[2 * idx, choice] = 0.0
        out[2 * idx + 1, choice] = 0.0
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="closed,route,both,cad,rcd")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    ap.add_argument("--split-scheme", default="pmid", choices=["pmid", "component", "legacy-evidence"],
                    help="legacy-evidence only reproduces the original exploratory free-form split")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    recs = [json.loads(l) for l in open(args.data)]
    if args.split_scheme == "component":
        components = guideline_components(recs)
        recs = [r | {"component": components[r["idx"]]} for r in recs]
    if args.split != "all":
        recs = [r for r in recs if record_split(r, args.split_scheme) == args.split]
    if args.limit:
        keep = set(sorted({r["idx"] for r in recs})[: args.limit])
        recs = [r for r in recs if r["idx"] in keep]

    def prompt(r, ev):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": render(ev) + f"Question:\n{stem(r['question'])}\n\n{INSTR}"}]
        kw = {"enable_thinking": False} if "qwen3" in args.model.lower() else {}
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    out = open(args.out, "w")
    for method in args.methods.split(","):
        pairs = []
        for r in recs:
            tgt, oth = ("current", "prior") if r["variant"] == "current" else ("prior", "current")
            E = r["evidence"]
            if method == "closed":
                pairs.append((r, [prompt(r, [])]))
            elif method == "route":
                pairs.append((r, [prompt(r, E[tgt])]))
            elif method == "both":
                pairs.append((r, [prompt(r, E["both"])]))
            elif method == "cad":
                pairs.append((r, [prompt(r, E[tgt]), prompt(r, [])]))
            elif method == "rcd":
                pairs.append((r, [prompt(r, E[tgt]), prompt(r, E[oth])]))
        contrastive = method in ("cad", "rcd")
        bs = args.batch // 2 if contrastive else args.batch
        for i in range(0, len(pairs), bs):
            chunk = pairs[i:i + bs]
            texts = [t for _, ps in chunk for t in ps]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            kw = dict(max_new_tokens=args.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            if contrastive:
                kw["logits_processor"] = LogitsProcessorList([PairContrast(args.alpha, args.beta)])
            with torch.no_grad():
                gen = model.generate(**enc, **kw)
            dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            step = 2 if contrastive else 1
            for j, (r, _) in enumerate(chunk):
                out.write(json.dumps({"idx": r["idx"], "variant": r["variant"], "method": method,
                                      "alpha": args.alpha if contrastive else 0.0, "model": args.model,
                                      "split_scheme": args.split_scheme, "split": record_split(r, args.split_scheme),
                                      "answer": dec[j * step].strip()}) + "\n")
            out.flush()
        print(method, "done", len(pairs))


if __name__ == "__main__":
    main()
