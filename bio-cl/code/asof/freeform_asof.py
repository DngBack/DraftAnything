"""Free-form as-of answers on the symmetric testbed. Run from bio-cl:
  python code/asof/freeform_asof.py gen --model Qwen/Qwen3-8B [--lora DIR] --out results/asof_ff/qwen3_8b.jsonl
  python code/asof/freeform_asof.py judge --inp results/asof_ff/qwen3_8b.jsonl --out results/asof_ff/qwen3_8b_judged.jsonl

Generation: both versions shown (original dates), no options; greedy, at most 160 tokens.
Judge (another family): which reference answer (older or newer version, random order) the response's
key content agrees with, or neither. Paired accuracy = current matches newer and historical matches older.
"""
import argparse
import hashlib
import json
import sys

sys.path.insert(0, 'code')
from eval_mcq import render_evidence  # noqa: E402

SYSTEM = 'You are a careful expert. Answer using the provided documents.'
JUDGE = ("A question was answered by an assistant. Compare the answer with two reference answers.\n\nQuestion:\n{q}\n\n"
         "Assistant answer:\n{a}\n\nReference 1:\n{r1}\n\nReference 2:\n{r2}\n\n"
         "Which reference does the assistant's answer agree with in its key content? If it agrees with both equally or with neither, "
         "choose 3. Respond with only one digit: 1, 2, or 3.")


def h(*xs):
    return int(hashlib.md5('|'.join(map(str, xs)).encode()).hexdigest(), 16)


def gen(args):
    from vllm import LLM, SamplingParams
    recs = [r for r in map(json.loads, open(args.data)) if r['mapping'] == 'original']
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_util, max_model_len=8192, quantization=args.quant,
              **({'enable_lora': True, 'max_lora_rank': 64} if args.lora else {}))
    tok = llm.get_tokenizer()
    kw = {'enable_thinking': False} if 'qwen3' in args.model.lower() else {}
    prompts = []
    for r in recs:
        user = render_evidence(r['evidence']['both']) + f"Question:\n{r['question']}\n\nAnswer in 1-3 sentences with the specific requirement or recommendation."
        msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw))
    sp = SamplingParams(temperature=0.0, max_tokens=160)
    if args.lora:
        from vllm.lora.request import LoRARequest
        outs = llm.generate(prompts, sp, lora_request=LoRARequest('a', 1, args.lora))
    else:
        outs = llm.generate(prompts, sp)
    with open(args.out, 'w') as f:
        for r, o in zip(recs, outs):
            f.write(json.dumps(dict(idx=r['idx'], item=r['item'], variant=r['variant'], domain=r['domain'], group=r['group'],
                                    question=r['question'], answer=o.outputs[0].text.strip(),
                                    ref_new=r['options'][r['cur_letter']], ref_old=r['options'][r['prior_letter']],
                                    model=args.model + (f'+{args.lora}' if args.lora else ''))) + '\n')


def judge(args):
    from vllm import LLM, SamplingParams
    rows = [json.loads(l) for l in open(args.inp)]
    llm = LLM(model=args.judge, gpu_memory_utilization=args.gpu_util, max_model_len=4096)
    tok = llm.get_tokenizer()
    digits = [tok.encode(d, add_special_tokens=False)[0] for d in '123']
    prompts, flip = [], []
    for r in rows:
        f = h(r['idx'], r['variant']) % 2 == 1
        r1, r2 = (r['ref_old'], r['ref_new']) if f else (r['ref_new'], r['ref_old'])
        flip.append(f)
        msgs = [{'role': 'user', 'content': JUDGE.format(q=r['question'], a=r['answer'], r1=r1, r2=r2)}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0, allowed_token_ids=digits))
    with open(args.out, 'w') as fo:
        for r, f, o in zip(rows, flip, outs):
            d = o.outputs[0].text.strip()
            lab = {'1': 'OLD' if f else 'NEW', '2': 'NEW' if f else 'OLD'}.get(d, 'NEITHER')
            fo.write(json.dumps(dict(r, label=lab, judge=args.judge)) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['gen', 'judge'])
    ap.add_argument('--model')
    ap.add_argument('--lora', default=None)
    ap.add_argument('--quant', default=None)
    ap.add_argument('--data', default='data/asof/asof_eval_v1.jsonl')
    ap.add_argument('--inp')
    ap.add_argument('--out', required=True)
    ap.add_argument('--judge', default='Qwen/Qwen2.5-72B-Instruct-AWQ')
    ap.add_argument('--gpu-util', type=float, default=0.3)
    args = ap.parse_args()
    gen(args) if args.mode == 'gen' else judge(args)


if __name__ == '__main__':
    main()
