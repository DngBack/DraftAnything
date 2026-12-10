"""E3 (simulation, CPU): utility vs excess leakage of the task-conditioned discrete channel on D1.

    CUDA_VISIBLE_DEVICES= python scripts/lv_e3_d1_frontier.py [--seed 0 --threads 16 --only R2:64:1.0]
      -> reports/latentvault/e3_d1_frontier.json (seed 0) or e3_d1_frontier_seed<k>.json

Records: private spans s (multi-hot), public context x (kept evidence + age bucket + sex), tasks T in
{dx, sys, urg} with authorized output A. The "cloud" is an MLP on [x ; embedding(T, k)].
Regimes:
  R1 strong client: the client encoder sees (s, x)  -> Proposition 1 predicts collapse to local solving
  R2 split context: the client sees s only, x is cloud-side context -> zero excess leakage cannot be sufficient
Channels: full (cloud sees s), none (cloud sees x only), local (client predicts A from its input and sends Â),
LV(K, lam): VQ code k with loss CE + lam * H_soft(k | A, T).
Leakage of a discrete channel: upper bound H_hat(k | A, T) (plug-in, Miller–Madow; Proposition 2) and lower
bound = max over span types of the attacker bits gain over the base (A, x) attacker (the per-type SUM is reported
separately as exposure; it is not a bound on the joint leakage); both summed over the 3 tasks (bits/record).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from privacy_llm.config import PROJECT_ROOT, REPORT_DIR  # noqa: E402
from privacy_llm.latent import leakage as L  # noqa: E402
from privacy_llm.latent import lv  # noqa: E402
from privacy_llm.latent.attacks import probes  # noqa: E402

D1 = PROJECT_ROOT / "data" / "latent" / "d1"
TASKS = ("dx", "sys", "urg")


def load(split, n):
    return [json.loads(line) for line in open(D1 / f"{split}.jsonl")][:n]


def featurize(rows, priv_vocab, pub_vocab, labels):
    S = np.zeros((len(rows), len(priv_vocab)), np.float32)
    X = np.zeros((len(rows), len(pub_vocab) + 12), np.float32)
    pi, ui = {s: i for i, s in enumerate(priv_vocab)}, {s: i for i, s in enumerate(pub_vocab)}
    for r, x in enumerate(rows):
        S[r, [pi[s] for s in x["restore"] if s in pi]] = 1
        X[r, [ui[s] for s in x["symptoms"] + x["antecedents"] if s in ui]] = 1
        X[r, len(pub_vocab) + min(x["age"] // 10, 9)] = 1
        X[r, len(pub_vocab) + 10 + (x["sex"] == "M")] = 1
    A = {t: np.array([labels[t][x[t]] for x in rows]) for t in TASKS}
    return torch.tensor(S), torch.tensor(X), {t: torch.tensor(a) for t, a in A.items()}


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Heads(nn.Module):
    def __init__(self, d, n_cls):
        super().__init__()
        self.h = nn.ModuleDict({t: nn.Linear(d, n_cls[t]) for t in TASKS})

    def forward(self, z, t):
        return self.h[t](z)


def batches(n, bs, rng):
    idx = rng.permutation(n)
    for s in range(0, n, bs):
        yield torch.tensor(idx[s: s + bs])


def train_plain(inp, A, n_cls, epochs=8, seed=0):
    """Classifier on `inp` for all tasks (shared trunk + per-task heads)."""
    torch.manual_seed(seed)
    trunk, heads = mlp(inp.shape[1], 256, 128), Heads(128, n_cls)
    opt = torch.optim.Adam(list(trunk.parameters()) + list(heads.parameters()), 2e-3)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for b in batches(len(inp), 512, rng):
            z = F.relu(trunk(inp[b]))
            loss = sum(F.cross_entropy(heads(z, t), A[t][b]) for t in TASKS)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return lambda x, t: heads(F.relu(trunk(x)), t).argmax(-1)


class LVSim(nn.Module):
    def __init__(self, d_client, d_pub, K, n_cls, r=16):
        super().__init__()
        self.enc = mlp(d_client, 128, 64)
        self.proj = lv.TaskProjection(64, r, len(TASKS))
        self.vq = lv.TaskVQ(len(TASKS), K, 64)
        self.code_emb = nn.Parameter(torch.randn(len(TASKS), K, 32) * 0.1)
        self.cloud = mlp(d_pub + 32, 256, 128)
        self.heads = Heads(128, n_cls)

    def code(self, c_in, ti):
        task = torch.full((len(c_in),), ti, dtype=torch.long)
        return self.vq(self.proj(self.enc(c_in), task), task)

    def cloud_logits(self, x, onehot, ti, t):
        emb = onehot @ self.code_emb[ti]
        return self.heads(F.relu(self.cloud(torch.cat([x, emb], -1))), t)


def train_lv(c_in, X, A, n_cls, K, lam, epochs=10, seed=0):
    torch.manual_seed(seed)
    m = LVSim(c_in.shape[1], X.shape[1], K, n_cls)
    opt = torch.optim.Adam(m.parameters(), 2e-3)
    rng = np.random.default_rng(seed)
    m.train()
    for ep in range(epochs):
        # warm-up: without it the entropy penalty drives the code to a constant before the task loss shapes it
        lam_ep = lam * min(1.0, ep / max(1, epochs // 2))
        for b in batches(len(X), 512, rng):
            loss = 0.0
            for ti, t in enumerate(TASKS):
                onehot, probs, _ = m.code(c_in[b], ti)
                loss = loss + F.cross_entropy(m.cloud_logits(X[b], onehot, ti, t), A[t][b])
                loss = loss + lam_ep * lv.soft_conditional_entropy(probs, A[t][b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    return m


def attacker_bits(S_att, X_att, A_att, k_att, S_te, X_te, A_te, k_te):
    """Lower bound: bits gained by adding the observed code (one-hot) to an (A, x) attacker; summed over span types."""
    Y_att, Y_te = S_att.numpy().astype(np.int8), S_te.numpy().astype(np.int8)
    a_tr, av = probes.onehot(list(A_att))
    a_te, _ = probes.onehot(list(A_te), av)
    base_tr, base_te = probes.hstack(a_tr, X_att.numpy()), probes.hstack(a_te, X_te.numpy())
    P_base = probes.multilabel_probe(base_tr, Y_att, base_te)
    k_tr, kv = probes.onehot(list(k_att))
    k_te_m, _ = probes.onehot(list(k_te), kv)
    P_lat = probes.multilabel_probe(probes.hstack(base_tr, k_tr), Y_att, probes.hstack(base_te, k_te_m))
    gains = L.bits_gain(P_base, P_lat, Y_te)
    # max_j = lower bound on joint I(S; k | A, x); sum_j = per-attribute exposure (not a bound)
    return (L.joint_lower_bound(gains), float(gains.sum()), 100 * L.recall_at_true_k(P_base, Y_te),
            100 * L.recall_at_true_k(P_lat, Y_te))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--only", default="", help="comma list regime:K:lam to run only these LV configs (no baselines)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    only = {tuple(x.split(":")) for x in args.only.split(",") if x}
    suffix = "" if args.seed == 0 and not only else (f"_seed{args.seed}" + ("_only" if only else ""))
    out_path = REPORT_DIR / "latentvault" / f"e3_d1_frontier{suffix}.json"
    train, att, test = load("train", 40000), load("train", 50000)[40000:], load("test", 5000)
    priv = sorted({s for x in train for s in x["restore"]})
    pub = sorted({s for x in train for s in x["symptoms"] + x["antecedents"]} - set(priv))
    labels = {t: {v: i for i, v in enumerate(sorted({x[t] for x in train + att + test}))} for t in TASKS}
    n_cls = {t: len(labels[t]) for t in TASKS}
    S_tr, X_tr, A_tr = featurize(train, priv, pub, labels)
    S_at, X_at, A_at = featurize(att, priv, pub, labels)
    S_te, X_te, A_te = featurize(test, priv, pub, labels)
    out = {"n_train": len(train), "n_attacker": len(att), "n_test": len(test), "n_private": len(priv),
           "n_public": len(pub), "runs": []}

    def report(regime, name, acc, h_up=None, bits_lo=None, extra=None):
        # per task: H_upper = H_hat(k | A) (bits), lower = max_j attacker gain (bits); summed over the 3 tasks
        row = {"regime": regime, "channel": name, "acc": acc, "H_upper_bits": h_up, "attacker_bits_lower": bits_lo}
        row.update(extra or {})
        out["runs"].append(row)
        print(json.dumps(row), flush=True)

    with torch.no_grad():
        pass
    full = train_plain(torch.cat([X_tr, S_tr], 1), A_tr, n_cls, seed=args.seed)
    none = train_plain(X_tr, A_tr, n_cls, seed=args.seed)
    with torch.no_grad():
        for name, f, inp in (("full", full, torch.cat([X_te, S_te], 1)), ("none", none, X_te)):
            acc = {t: 100 * float((f(inp, t) == A_te[t]).float().mean()) for t in TASKS}
            report("both", name, acc)

    for regime, c_tr, c_at, c_te in (("R1", torch.cat([S_tr, X_tr], 1), torch.cat([S_at, X_at], 1), torch.cat([S_te, X_te], 1)),
                                     ("R2", S_tr, S_at, S_te)):
        local = train_plain(c_tr, A_tr, n_cls, seed=args.seed)
        with torch.no_grad():
            acc, h_up, bits, expo = {}, 0.0, 0.0, 0.0
            for t in TASKS:
                p_te, p_at = local(c_te, t), local(c_at, t)
                acc[t] = 100 * float((p_te == A_te[t]).float().mean())
                h_up += L.conditional_entropy_bits(p_te.tolist(), A_te[t].tolist())
                lo, ex, _, _ = attacker_bits(S_at, X_at, A_at[t].numpy(), p_at.numpy(), S_te, X_te, A_te[t].numpy(), p_te.numpy())
                bits += lo
                expo += ex
        report(regime, "local", acc, h_up, bits, {"per_attribute_exposure_bits": expo})
        for K in (2, 4, 16, 64):
            for lam in (0.0, 0.03, 0.1, 0.3, 1.0):
                if only and (regime, str(K), str(lam)) not in only:
                    continue
                m = train_lv(c_tr, X_tr, A_tr, n_cls, K, lam, seed=args.seed)
                with torch.no_grad():
                    acc, h_up, bits, expo, recs = {}, 0.0, 0.0, 0.0, {}
                    for ti, t in enumerate(TASKS):
                        oh_te, _, k_te = m.code(c_te, ti)
                        _, _, k_at = m.code(c_at, ti)
                        acc[t] = 100 * float((m.cloud_logits(X_te, oh_te, ti, t).argmax(-1) == A_te[t]).float().mean())
                        h_up += L.conditional_entropy_bits(k_te.tolist(), A_te[t].tolist())
                        lo, ex, rb, rl = attacker_bits(S_at, X_at, A_at[t].numpy(), k_at.numpy(), S_te, X_te,
                                                       A_te[t].numpy(), k_te.numpy())
                        bits += lo
                        expo += ex
                        recs[t] = [round(rb, 2), round(rl, 2)]
                report(regime, f"LV(K={K},lam={lam})", acc, h_up, bits, {"K": K, "lam": lam, "recall_base_latent": recs,
                                                                   "per_attribute_exposure_bits": expo})
                out_path.write_text(json.dumps(out, indent=1))
    out["seed"] = args.seed
    out_path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
