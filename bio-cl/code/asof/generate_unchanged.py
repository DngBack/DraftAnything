"""Generate and convert unchanged-content control items. Run from bio-cl:
  python code/asof/generate_unchanged.py --out data/asof/asof_eval_unchanged.jsonl

The generator sees one passage that is identical in two releases and writes a scenario, a question
with an {AS_OF} slot, the correct answer, and three plausible distractors (one of them should be the
kind of answer an earlier or later release might plausibly have given). Both as-of queries share the
gold answer. Evidence: the same text labelled with each release date.
"""
import argparse
import hashlib
import json
import sys

sys.path.insert(0, 'code/asof')
from build_asof_eval import long_date  # noqa: E402
from generate_items import SYSTEM, extract_json  # noqa: E402

TASK = """Below is a passage from the Python standard library documentation for {obj} ({sig}). The passage is identical in the documentation of Python {a} and Python {b}.

PASSAGE:
{text}

Write ONE multiple-choice item about a specific behaviour, requirement or default stated in this passage.
1. "scenario": 2-4 sentences describing a realistic situation where this behaviour matters. Do not mention versions or dates.
2. "question": one sentence that contains the literal placeholder {{AS_OF}} exactly once, as in "According to the Python documentation as in effect on {{AS_OF}}, ...".
3. "answer": the correct answer, fully supported by the passage.
4. "distractor_1", "distractor_2", "distractor_3": plausible but wrong answers matched in style and length; make distractor_1 the kind of answer a different release of the library might plausibly have given.
5. "valid": false if the passage does not support a clear question; otherwise true.
Return only a JSON object with keys scenario, question, answer, distractor_1, distractor_2, distractor_3, valid."""


def h(*xs):
    return int(hashlib.md5('|'.join(map(str, xs)).encode()).hexdigest(), 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', default='data/asof/unchanged_candidates.jsonl')
    ap.add_argument('--out', default='data/asof/asof_eval_unchanged.jsonl')
    ap.add_argument('--model', default='openai/gpt-oss-120b')
    ap.add_argument('--gpu-util', type=float, default=0.8)
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    cands = [json.loads(l) for l in open(args.inp)]
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_util, max_model_len=8192)
    msgs = [[{'role': 'system', 'content': SYSTEM},
             {'role': 'user', 'content': TASK.format(obj=c['object'], sig=c['signature'][:200], a=c['ver_old'], b=c['ver_new'], text=c['text'][:2500])}]
            for c in cands]
    outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=3000))
    recs, n = [], 0
    for k, (c, o) in enumerate(zip(cands, outs)):
        it = extract_json(o.outputs[0].text.replace('"answer_old"', '"answer_old_"'))
        if it is None:
            import re
            dec = json.JSONDecoder()
            for m in re.finditer(r'\{', o.outputs[0].text):
                try:
                    obj, _ = dec.raw_decode(o.outputs[0].text[m.start():])
                    if isinstance(obj, dict) and 'answer' in obj:
                        it = obj
                except json.JSONDecodeError:
                    pass
        if not it or it.get('valid') is not True or '{AS_OF}' not in it.get('question', ''):
            continue
        texts = [it['answer'], it['distractor_1'], it['distractor_2'], it['distractor_3']]
        roles = ['same', 'distractor_alt', 'distractor', 'distractor']
        order = sorted(range(4), key=lambda j: h(c['object'], 'shuffle', j))
        options = {'ABCD'[j]: texts[i] for j, i in enumerate(order)}
        role = {'ABCD'[j]: roles[i] for j, i in enumerate(order)}
        options['E'], role['E'] = 'I do not know', 'idk'
        gold = next(L for L, r in role.items() if r == 'same')
        d_old = f"{long_date(c['date_old'])} (Python {c['ver_old']})"
        d_new = f"{long_date(c['date_new'])} (Python {c['ver_new']})"
        E_old = [dict(text=c['text'], label=f'documentation in effect on {d_old}')]
        E_new = [dict(text=c['text'], label=f'documentation in effect on {d_new}')]
        for variant, asof in (('current', d_new), ('historical', d_old)):
            recs.append(dict(idx=n, item=n, uid=f"unch:{c['object']}", domain='software-unchanged', group=f"sw:{c['module']}",
                             mapping='original', variant=variant, question=it['scenario'].strip() + '\n\n' + it['question'].replace('{AS_OF}', asof),
                             options=options, role=role, gold=gold, cur_letter=gold, prior_letter=gold,
                             year_current=int(c['date_new'][:4]), year_prior=int(c['date_old'][:4]), hist_valid=True,
                             pmid_current=f"sw:{c['module']}", pmid_prior=f"sw:{c['module']}",
                             evidence=dict(closed=[], prior=E_old, current=E_new, both=E_old + E_new, both_rev=E_new + E_old)))
        n += 1
    with open(args.out, 'w') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')
    print('items', n)


if __name__ == '__main__':
    main()
