"""Is the requested year represented but unused? Temporal-query direction and steering.

Current and historical queries of a pair share vignette, options and evidence; only the requested
year differs. For each layer L we take the residual stream at the answer position and define
u_L = mean_dev(h_hist - h_cur) (unit-normalised) and the midpoint m_L of the projections.

(1) Representation: test AUC of the projection h.u_L for separating historical from current queries,
    and how the projection relates to the behavioural choice.
(2) Steering (query-agnostic amplification): h' = h + lam * ((h.u_L) - m_L) * u_L at the answer
    position of layer L. Positive lam pushes each query further toward its own requested time.
    L and lam are chosen on the component development split by mean accuracy.

Run from bio-cl:  python code/mech_steer.py --model Qwen/Qwen3-4B --cond both --out results/mech/steer_qwen3_4b_both.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, 'code')
from eval_mcq import SYSTEM, build_user  # noqa: E402
from splits import guideline_components, split_of  # noqa: E402

LETTERS = 'ABCDE'


def load_pairs(path):
    meta = {(r['idx'], r['variant']): r for r in map(json.loads, open(path))}
    groups = guideline_components(list(meta.values()))
    ids = [i for (i, v) in meta if v == 'current' and meta[i, 'historical']['hist_valid']]
    return meta, groups, sorted(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', default='data/processed/tempomed_conditions.jsonl')
    ap.add_argument('--cond', default='both', help='evidence condition used for prompts (both or prior)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--lams', default='0,1,2,4,8,16,32')
    ap.add_argument('--layer-stride', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    lams = [float(x) for x in args.lams.split(',')]

    meta, groups, ids = load_pairs(args.data)
    if args.limit:
        ids = [i for i in ids if split_of(groups[i]) == 'dev'][:args.limit] + [i for i in ids if split_of(groups[i]) == 'test'][:args.limit]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map='cuda:0')
    model.eval()
    layers = model.model.layers
    nL = len(layers)
    letter_ids = [tok.encode(L, add_special_tokens=False)[0] for L in LETTERS]
    kw = {'enable_thinking': False} if 'qwen3' in args.model.lower() else {}

    def prompt(r):
        msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': build_user(r, args.cond)}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    state = {'L': None, 'lam': 0.0, 'u': None, 'm': 0.0}
    captured = {}

    def make_hook(li):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[li] = h[:, -1, :].float().detach()
            if state['L'] == li and state['lam'] != 0.0:
                u = state['u'].to(h.dtype)
                proj = (h[:, -1, :].float() @ state['u'].float()) - state['m']
                h[:, -1, :] = h[:, -1, :] + (state['lam'] * proj).to(h.dtype)[:, None] * u[None, :]
            return out
        return hook

    for li, layer in enumerate(layers):
        layer.register_forward_hook(make_hook(li))

    @torch.no_grad()
    def prefix(r):
        enc = tok(prompt(r), return_tensors='pt').to('cuda:0')
        n = enc.input_ids.shape[1]
        out = model(input_ids=enc.input_ids[:, :-1], use_cache=True)
        return enc.input_ids[:, -1:], out.past_key_values, n - 1

    @torch.no_grad()
    def last(tokid, cache, plen, opts):
        out = model(input_ids=tokid, past_key_values=cache, use_cache=True)
        cache.crop(-1)
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        s = {L: lp[letter_ids[k]].item() for k, L in enumerate(LETTERS) if L in opts}
        return max(s, key=s.get), {L: v for L, v in s.items()}, {li: captured[li][0].cpu() for li in captured}

    # Pass 1: hidden states at the answer position for every query (no steering).
    H = {}
    for n_i, i in enumerate(ids):
        for v in ('current', 'historical'):
            r = meta[i, v]
            tokid, cache, plen = prefix(r)
            state['L'] = None
            _, _, hs = last(tokid, cache, plen, r['options'])
            H[i, v] = torch.stack([hs[li] for li in range(nL)])
            del cache
        if n_i % 100 == 0:
            print('pass1', n_i, len(ids), flush=True)

    dev = [i for i in ids if split_of(groups[i]) == 'dev']
    test = [i for i in ids if split_of(groups[i]) == 'test']
    U, M, auc = {}, {}, {}
    for li in range(nL):
        d = torch.stack([H[i, 'historical'][li] - H[i, 'current'][li] for i in dev]).mean(0)
        u = d / d.norm()
        pdev = [float(H[i, v][li] @ u) for i in dev for v in ('current', 'historical')]
        U[li], M[li] = u, float(np.mean(pdev))
        pt_h = np.array([float(H[i, 'historical'][li] @ u) for i in test])
        pt_c = np.array([float(H[i, 'current'][li] @ u) for i in test])
        auc[li] = float(np.mean(pt_h[:, None] > pt_c[None, :]))
    print('probe AUC by layer', {k: round(v, 3) for k, v in auc.items()}, flush=True)

    def acc(preds, idl):
        cur = np.mean([preds[i, 'current'] == meta[i, 'current']['gold'] for i in idl])
        his = np.mean([preds[i, 'historical'] == meta[i, 'historical']['gold'] for i in idl])
        pair = np.mean([preds[i, 'current'] == meta[i, 'current']['gold'] and preds[i, 'historical'] == meta[i, 'historical']['gold'] for i in idl])
        return dict(current=float(cur), historical=float(his), mean=float((cur + his) / 2), paired=float(pair))

    # Pass 2: every query, one prefix, all steering configurations on the final token.
    grid_layers = list(range(nL // 4, nL, args.layer_stride))
    configs = [(grid_layers[0], 0.0)] + [(li, lam) for li in grid_layers for lam in lams if lam != 0.0]
    P = {c: {} for c in configs}
    for n_i, i in enumerate(ids):
        for v in ('current', 'historical'):
            r = meta[i, v]
            tokid, cache, plen = prefix(r)
            for (li, lam) in configs:
                state.update(L=li, lam=lam, u=U[li].to('cuda:0'), m=M[li])
                P[li, lam][i, v] = last(tokid, cache, plen, r['options'])[0]
            del cache
        if n_i % 100 == 0:
            print('pass2', n_i, len(ids), flush=True)
    dev_scores = {c: acc(P[c], dev) for c in configs}
    best = max(dev_scores, key=lambda k: (dev_scores[k]['mean'], -k[1]))
    results = {name: dict(layer=c[0], lam=c[1], **acc(P[c], test), preds={f'{i}|{v}': P[c][i, v] for i in test for v in ('current', 'historical')})
               for name, c in {'base': configs[0], 'steer': best}.items()}
    test_grid = {f'{c[0]}|{c[1]}': acc(P[c], test) for c in configs}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(model=args.model, cond=args.cond, n_dev=len(dev), n_test=len(test),
                                              probe_auc=auc, dev_grid={f'{k[0]}|{k[1]}': v for k, v in dev_scores.items()}, test_grid=test_grid,
                                              results=results), indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'preds'} for k, v in results.items()}, indent=1))


if __name__ == '__main__':
    main()
