"""Logit lens over layers: when does the model prefer the older vs the newer option? Run from bio-cl:
  python code/mech_logitlens.py --model Qwen/Qwen3-4B --out results/mech/lens_qwen3_4b.json

For every component-test pair (both versions in context), project the answer-position residual of
each layer through the final norm and unembedding, restrict to the option letters, and record
log p(older option) - log p(newer option) for the current and the historical query.
"""
import argparse
import json
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, 'code')
from eval_mcq import SYSTEM, build_user  # noqa: E402
from splits import guideline_components, split_of  # noqa: E402

LETTERS = 'ABCDE'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', default='data/processed/tempomed_conditions.jsonl')
    ap.add_argument('--cond', default='both')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    recs = list(map(json.loads, open(args.data)))
    meta = {(r['idx'], r['variant']): r for r in recs}
    groups = guideline_components(recs)
    ids = sorted(i for (i, v) in meta if v == 'current' and meta[i, 'historical']['hist_valid'] and split_of(groups[i]) == 'test')
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map='cuda:0')
    model.eval()
    norm, head = model.model.norm, model.lm_head
    letter_ids = torch.tensor([tok.encode(L, add_special_tokens=False)[0] for L in LETTERS], device='cuda:0')
    kw = {'enable_thinking': False} if 'qwen3' in args.model.lower() else {}
    out = {}
    with torch.no_grad():
        for n, i in enumerate(ids):
            for v in ('current', 'historical'):
                r = meta[i, v]
                msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': build_user(r, args.cond)}]
                enc = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw), return_tensors='pt').to('cuda:0')
                hs = model(**enc, output_hidden_states=True).hidden_states  # embeddings + each layer
                h = torch.stack([x[0, -1] for x in hs[1:]])
                logits = head(norm(h)).float()[:, letter_ids]
                lp = torch.log_softmax(logits, -1)
                ci, pi = LETTERS.index(r['cur_letter']), LETTERS.index(r['prior_letter'])
                out[f'{i}|{v}'] = dict(old_minus_new=(lp[:, pi] - lp[:, ci]).tolist(),
                                       final_role=r['role'][LETTERS[int(lp[-1].argmax())]])
            if n % 100 == 0:
                print(n, len(ids), flush=True)
    L = len(next(iter(out.values()))['old_minus_new'])
    summ = {}
    for v in ('current', 'historical'):
        arr = np.array([out[f'{i}|{v}']['old_minus_new'] for i in ids])
        summ[v] = dict(mean=arr.mean(0).tolist(), frac_old=(arr > 0).mean(0).tolist())
    # Historical queries answered with the newer option at the output: was the older option ahead at some layer?
    wrong = [i for i in ids if out[f'{i}|historical']['final_role'] == 'cur']
    arr = np.array([out[f'{i}|historical']['old_minus_new'] for i in wrong])
    summ['hist_final_newer'] = dict(n=len(wrong), frac_old=(arr > 0).mean(0).tolist(),
                                    ever_old_after_mid=float(np.mean((arr[:, L // 2:] > 0).any(1))))
    json.dump(dict(model=args.model, n=len(ids), layers=L, summary=summ, items=out), open(args.out, 'w'))
    print(json.dumps({k: {kk: (np.round(vv, 2).tolist() if isinstance(vv, list) else vv) for kk, vv in s.items()} for k, s in summ.items()}))


if __name__ == '__main__':
    main()
