"""Verify generated items with a model from a different family than the generator. Run from bio-cl.

For each item, ask four yes/no support questions: OLD text -> answer_old (must be yes), NEW text ->
answer_new (yes), OLD text -> answer_new (no), NEW text -> answer_old (no). Also checks length
matching programmatically. Writes the same rows with a 'verify' field.
"""
import argparse
import json
import math

from vllm import LLM, SamplingParams

Q = ("Text from {src}:\n\"\"\"\n{text}\n\"\"\"\n\nScenario: {scenario}\n\nCandidate answer: {answer}\n\n"
     "Using only the text above, is the candidate answer what this text requires or specifies for the scenario? "
     "Answer Yes or No.")


def texts(c):
    if c['domain'] == 'law':
        return '\n'.join(c['old_changed']), '\n'.join(c['new_changed'])
    if c['domain'] == 'medicine':
        return c['old_text'], c['new_text']
    return c['old_text'], c['new_text']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='Qwen/Qwen2.5-72B-Instruct-AWQ')
    ap.add_argument('--gpu-util', type=float, default=0.85)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.inp)]
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_util, max_model_len=6144)
    tok = llm.get_tokenizer()
    yes, no = tok.encode('Yes', add_special_tokens=False)[0], tok.encode('No', add_special_tokens=False)[0]
    prompts, keys = [], []
    for k, r in enumerate(rows):
        if not r['ok']:
            continue
        c, it = r['source'], r['item']
        old, new = texts(c)
        for name, t, a in (('old_old', old, it['answer_old']), ('new_new', new, it['answer_new']),
                           ('old_new', old, it['answer_new']), ('new_old', new, it['answer_old'])):
            msgs = [{'role': 'user', 'content': Q.format(src=c.get('source', 'the document'), text=t[:4000],
                                                          scenario=it['scenario'], answer=a)}]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            keys.append((k, name))
    sp = SamplingParams(max_tokens=1, temperature=0, logprobs=2, allowed_token_ids=[yes, no])
    outs = llm.generate(prompts, sp)
    ver = {}
    for (k, name), o in zip(keys, outs):
        lp = o.outputs[0].logprobs[0]
        ly, ln = (lp[t].logprob if t in lp else -1e9 for t in (yes, no))
        z = max(-60.0, min(60.0, ly - ln))
        ver.setdefault(k, {})[name] = 1 / (1 + math.exp(-z))
    n_pass = 0
    with open(args.out, 'w') as f:
        for k, r in enumerate(rows):
            v = ver.get(k)
            if v:
                it = r['item']
                la, lb = len(it['answer_old']), len(it['answer_new'])
                v['length_ratio'] = min(la, lb) / max(la, lb)
                v['pass'] = (v['old_old'] >= .5 and v['new_new'] >= .5 and v['old_new'] < .5 and v['new_old'] < .5
                             and v['length_ratio'] >= .7)
                n_pass += v['pass']
            r['verify'] = v
            f.write(json.dumps(r) + '\n')
    print('verified', len(ver), 'pass', n_pass)


if __name__ == '__main__':
    main()
