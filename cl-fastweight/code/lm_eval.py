"""Continuous in-context memory evals for trained small LMs (checkpoints from lm_train.py).

1) fact choice: 8 facts "The secret number of X is NNNN.", L distractor tokens (kv facts or val text),
   query the fact at position j (0 = oldest). Score = log-prob of the true value vs the 7 other stored
   values (8-way choice accuracy) and the true value's NLL.
2) copy: a random 64-token span from val text, L distractor tokens, the same span again; per-token loss on
   the second copy (vs. the first copy's loss = no-memory baseline).
"""
import argparse, json, random
import numpy as np, torch, torch.nn.functional as F
from lm_train import LM, DATA

WORDS = ["apple", "river", "stone", "cloud", "tiger", "piano", "maple", "ocean", "candle", "forest", "silver",
         "garden", "rocket", "violet", "harbor", "falcon", "marble", "copper", "meadow", "lantern"]
NAMES = [a + b for a in WORDS for b in WORDS if a != b]


def seq_logprob(model, ids, start, length):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(ids)[0].float()
    lp = F.log_softmax(lg[start - 1:start - 1 + length], -1)
    return lp.gather(-1, ids[0, start:start + length, None]).sum().item()


def fact_choice(model, tok, val, lengths, n, rng):
    res = {}
    for kind in ("kv", "text"):
        for L in lengths:
            acc, nll = [], []
            for _ in range(n):
                ns = rng.sample(NAMES, 8); vs = rng.sample(range(1000, 10000), 8)
                j = 0
                pre = tok(" ".join(f"The secret number of {a} is {b}." for a, b in zip(ns, vs)), add_special_tokens=False).input_ids
                if kind == "kv":
                    dis = tok(" ".join(f"The secret number of {rng.choice(NAMES)} is {rng.randrange(1000, 10000)}." for _ in range(300)),
                              add_special_tokens=False).input_ids[:L]
                else:
                    i = rng.randrange(0, len(val) - L - 1); dis = val[i:i + L].astype(np.int64).tolist()
                q = tok(f" The secret number of {ns[j]} is", add_special_tokens=False).input_ids
                ctx = pre + dis + q
                scores = []
                for v in vs:
                    a = tok(f" {v}", add_special_tokens=False).input_ids
                    scores.append(seq_logprob(model, torch.tensor([ctx + a]).cuda(), len(ctx), len(a)))
                acc.append(int(int(np.argmax(scores)) == j)); nll.append(-scores[j])
            res[f"{kind}_{L}"] = {"acc8": float(np.mean(acc)), "nll": float(np.mean(nll))}
            print(kind, L, res[f"{kind}_{L}"], flush=True)
    return res


def copy_eval(model, val, lengths, n, rng, span=64):
    res = {}
    for L in lengths:
        l1, l2 = [], []
        for _ in range(n):
            i = rng.randrange(0, len(val) - 4096); s = val[i:i + span].astype(np.int64).tolist()
            k = rng.randrange(0, len(val) - L - 1); dis = val[k:k + L].astype(np.int64).tolist()
            ids = torch.tensor([s + dis + s]).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(ids)[0].float()
            tl = F.cross_entropy(lg[:-1], ids[0, 1:], reduction="none")
            l1.append(tl[:span - 1].mean().item()); l2.append(tl[span + L:].mean().item())
        res[str(L)] = {"first": float(np.mean(l1)), "second": float(np.mean(l2))}
        print("copy", L, res[str(L)], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("m-a-p/1.3B-100B-GatedDeltaNet-pure")
    model = LM(a.variant).cuda(); model.load_state_dict(torch.load(a.ckpt, map_location="cuda")); model.eval()
    val = np.memmap(f"{DATA}/val.bin", dtype=np.uint16, mode="r")
    out = {"fact": fact_choice(model, tok, val, (0, 64, 256, 1024), a.n, random.Random(0)),
           "copy": copy_eval(model, val, (0, 256, 1024, 1900), a.n, random.Random(1))}
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
