"""Can a model tell which of two recommendations is newer, without any guideline text?

For each TempoMed item we show the current- and prior-version options (both orders) and ask which
belongs to the more recent version of the guideline. No vignette, no evidence, no years.
Run from bio-cl:
  python code/probe_progress_prior.py --model Qwen/Qwen3-4B --out results/progress_qwen3_4b.jsonl
Variants: --topic adds only the guideline name (no year); default shows recommendations only.
"""
import argparse
import json
import math
import re

from vllm import LLM, SamplingParams

SYSTEM = "You are a careful clinical expert."


def guideline_name(question):
    m = re.search(r'According to (?:the )?(.*?) (?:guideline|guidance|consensus|recommendations?)\b', question)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', default='data/processed/tempomed_conditions.jsonl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--topic', action='store_true')
    ap.add_argument('--source', choices=['options', 'passages'], default='options',
                    help='options: GPT-written benchmark options; passages: authentic guideline excerpts with years masked')
    ap.add_argument('--quant', default=None)
    ap.add_argument('--gpu-util', type=float, default=0.10)
    args = ap.parse_args()
    recs = [r for r in map(json.loads, open(args.data)) if r['variant'] == 'current']
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_util, max_model_len=4096,
              enable_prefix_caching=True, quantization=args.quant, logprobs_mode='processed_logprobs')
    tok = llm.get_tokenizer()
    ids = {L: tok.encode(L, add_special_tokens=False)[0] for L in 'AB'}
    prompts, meta = [], []
    for r in recs:
        if args.source == 'options':
            new, old = r['options'][r['cur_letter']], r['options'][r['prior_letter']]
        else:
            if not r['evidence']['current'] or not r['evidence']['prior']:
                continue
            mask = lambda ps: re.sub(r'(?<!\d)(?:19|20)\d\d(?!\d)', 'XXXX', '\n'.join(p['text'] for p in ps))[:2500]
            new, old = mask(r['evidence']['current']), mask(r['evidence']['prior'])
        topic = guideline_name(r['question']) if args.topic else None
        for order in ('new-first', 'old-first'):
            a, b = (new, old) if order == 'new-first' else (old, new)
            noun = 'recommendations' if args.source == 'options' else 'excerpts'
            ctx = f"Both {noun} come from successive versions of the same clinical guideline{f' ({topic})' if topic else ''}."
            user = (f"{ctx} One is from the earlier version and one from the later, revised version.\n\n"
                    f"A. {a}\nB. {b}\n\nWhich "+("recommendation" if args.source == "options" else "excerpt")+" is from the more recent version? "
                    "Respond with only the letter A or B.")
            msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]
            kw = {'enable_thinking': False} if 'qwen3' in args.model.lower() else {}
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw))
            meta.append((r, order))
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=2, allowed_token_ids=list(ids.values()))
    outs = llm.generate(prompts, sp)
    with open(args.out, 'w') as f:
        for (r, order), o in zip(meta, outs):
            lp = o.outputs[0].logprobs[0]
            la, lb = (lp[ids[L]].logprob if ids[L] in lp else -1e9 for L in 'AB')
            p_a = 1 / (1 + math.exp(lb - la))
            p_new = p_a if order == 'new-first' else 1 - p_a
            f.write(json.dumps(dict(idx=r['idx'], order=order, p_new=p_new, year_current=r['year_current'],
                                    year_prior=r['year_prior'], model=args.model, topic=args.topic, source=args.source)) + '\n')
    print('wrote', len(meta))


if __name__ == '__main__':
    main()
