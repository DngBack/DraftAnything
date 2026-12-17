"""Generate symmetric paired "as-of" questions from authentic version pairs with a generator LLM.

The generator sees only the changed passages of the two versions. It must write a scenario that is
compatible with both versions, one question template with an {AS_OF} slot, the requirement under
each version in matched style and length, and two distractors. A separate verification pass
(verify_items.py) checks support and neutrality. Run from bio-cl, e.g.
  python code/asof/generate_items.py --domain law --inp data/asof/law_candidates.jsonl --out data/asof/law_generated.jsonl
"""
import argparse
import json
import re

from vllm import LLM, SamplingParams

SYSTEM = ("You write rigorous evaluation items for a study of how language models answer questions about a "
          "specific version of a document. You follow the format exactly and never add facts that are not in the "
          "provided text.")

TASK = """Below are two versions of the same passage from {source}. The OLD version was in effect until {date_old}; the NEW version took effect on {date_new}. Only the passages that changed are shown, with a little context.

CONTEXT: {context}

OLD VERSION:
{old}

NEW VERSION:
{new}

Write ONE multiple-choice item that tests exactly one substantive difference between the versions.

Requirements:
1. "scenario": 2-5 sentences describing a realistic situation in which the changed provision applies. The scenario must be equally compatible with both versions: it must not contain any detail that makes either version's answer wrong, irrelevant or less appropriate, and it must not hint at which version applies. Do not mention dates or versions.
2. "question": one sentence asking what {source_short} requires, permits or specifies in this situation. It must contain the literal placeholder {{AS_OF}} exactly once, as in "According to {source_short} as in effect on {{AS_OF}}, ...".
3. "answer_old": the correct answer according to the OLD version only. "answer_new": the correct answer according to the NEW version only. Both must be fully supported by their own text, must clearly differ, and must be written in the same style, with similar length (within 20%) and the same level of specificity. Do not use words such as "new", "updated", "revised", "now", "previously", "former" or "current".
4. "distractor_1", "distractor_2": plausible answers supported by neither version, matched in style and length to the two answers.
5. "changed_aspect": a short phrase naming what changed (e.g. "reporting deadline", "dose threshold").
6. "valid": false if the change is only editorial, renumbering, a cross-reference, a correction of a typo, or cannot support a question with two different correct answers; otherwise true.

Return only a JSON object with keys scenario, question, answer_old, answer_new, distractor_1, distractor_2, changed_aspect, valid."""


def extract_json(text):
    """Return the last decodable JSON object with the expected keys (gpt-oss may emit reasoning first)."""
    if 'assistantfinal' in text:
        text = text.split('assistantfinal')[-1]
    dec = json.JSONDecoder()
    best = None
    for m in re.finditer(r'\{', text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and 'answer_old' in obj:
            best = obj
    return best


def law_prompt(c):
    src = f"the US Code of Federal Regulations, {c['title']} CFR § {c['section']} ({c['name'].split('   ')[-1].strip()})"
    short = f"{c['title']} CFR § {c['section']}"
    return TASK.format(source=src, source_short=short, date_old=c['date_old'], date_new=c['date_new'],
                       context=c['heading'][:400], old='\n'.join(c['old_changed'])[:2500], new='\n'.join(c['new_changed'])[:2500])


def med_prompt(c):
    src = c['source']
    return TASK.format(source=src, source_short=c['source_short'], date_old=c['date_old'], date_new=c['date_new'],
                       context=c['context'][:600], old=c['old_text'][:2500], new=c['new_text'][:2500])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', choices=['law', 'medicine', 'software'], required=True)
    ap.add_argument('--inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='openai/gpt-oss-120b')
    ap.add_argument('--gpu-util', type=float, default=0.85)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    cands = [json.loads(l) for l in open(args.inp)]
    if args.limit:
        cands = cands[:args.limit]
    build = {'law': law_prompt, 'medicine': med_prompt, 'software': med_prompt}[args.domain]
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_util, max_model_len=8192)
    msgs = [[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': build(c)}] for c in cands]
    sp = SamplingParams(temperature=0.0, max_tokens=3000)
    outs = llm.chat(msgs, sp)
    n_ok = 0
    with open(args.out, 'w') as f:
        for c, o in zip(cands, outs):
            text = o.outputs[0].text
            item = extract_json(text)
            ok = bool(item) and item.get('valid') is True and '{AS_OF}' in item.get('question', '') and all(
                item.get(k) for k in ('scenario', 'answer_old', 'answer_new', 'distractor_1', 'distractor_2'))
            n_ok += ok
            f.write(json.dumps(dict(source=c, item=item, ok=ok, raw=text[-4000:])) + '\n')
    print('generated', len(cands), 'valid', n_ok)


if __name__ == '__main__':
    main()
