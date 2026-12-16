"""Mechanistic analysis of trained SAR span models.

For every query we compute, per layer/head, the exact signal retention of the stored association
and the crosstalk mass accumulated after it was written (Prop. 2 with the model's real keys/gates):
    u <- A_t u  backwards from the read position T to the write position tau (exclusive),
    r = q_hat . u_tau-path,  I = sum_t (beta_t k_t.u)^2 |v_t|^2 / E|v|^2
and test whether log SNR = log(r^2 / I) predicts which queries are answered correctly.
Also reports the learned write strengths beta on key vs value tokens and decay alpha.
"""
import argparse, json, glob, re, sys
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import synth_train as ST

CAP = []


def install():
    import fla.layers.gated_deltanet as G, fla.layers.delta_net as D
    og, od = G.chunk_gated_delta_rule, D.chunk_delta_rule

    def wg(q, k, v, g, beta, **kw):
        gg = -kw["A_log"].float().exp() * F.softplus(g.float() + kw["dt_bias"].float())
        CAP.append(dict(q=q.detach().float(), k=k.detach().float(), v=v.detach().float(), g=gg.detach(),
                        b=beta.detach().float().sigmoid()))
        return og(q=q, k=k, v=v, g=g, beta=beta, **kw)

    def wd(q, k, v, beta, **kw):
        CAP.append(dict(q=q.detach().float(), k=k.detach().float(), v=v.detach().float(),
                        g=torch.zeros_like(beta.float()), b=beta.detach().float()))
        return od(q=q, k=k, v=v, beta=beta, **kw)
    G.chunk_gated_delta_rule, D.chunk_delta_rule = wg, wd


@torch.no_grad()
def query_snr(c, b, tau, T):
    """exact retention / crosstalk for sample b, write at tau, read at T (all heads)."""
    q = F.normalize(c["q"][b, T], dim=-1)                     # [H,d]
    k = F.normalize(c["k"][b, tau + 1:T + 1], dim=-1)         # [L,H,d]
    beta, g = c["b"][b, tau + 1:T + 1], c["g"][b, tau + 1:T + 1]
    vn = c["v"][b, tau + 1:T + 1].norm(dim=-1) ** 2 / (c["v"][b].norm(dim=-1) ** 2).mean(0)
    u = q.clone(); I = torch.zeros(q.shape[0], device=q.device)
    for t in range(k.shape[0] - 1, -1, -1):
        ku = (u * k[t]).sum(-1)
        I += (beta[t] * ku) ** 2 * vn[t]
        u = (u - beta[t][:, None] * ku[:, None] * k[t]) * g[t].exp()[:, None]
    # the association itself is written at tau with strength beta_tau and key k_tau
    ktau = F.normalize(c["k"][b, tau], dim=-1)
    sig = c["b"][b, tau] * (u * ktau).sum(-1)
    return sig, I


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="../results/span/S1_*_s0.pt")
    ap.add_argument("--P", type=int, default=256)
    ap.add_argument("--out", default="../results/trained_mech.json")
    a = ap.parse_args()
    install()
    dev = "cuda"
    task = ST.Task()
    res = {}
    for f in sorted(glob.glob(a.glob)):
        meta = json.load(open(f.replace(".pt", ".json")))
        args = meta["args"]
        if meta["log"][-1][1] > 1.0:
            print(f, "skipped (did not train)"); continue
        ST.HD, ST.EV = args["head_dim"], args["expand_v"]
        model = ST.Model(args["kind"], task.vocab, args["d"], args["H"], args["layers"]).to(dev)
        model.load_state_dict(torch.load(f, map_location=dev)); model.eval()
        g = torch.Generator(device=dev).manual_seed(7)
        tok, tgt, m = task.batch(16, 1, a.P, 0.0, 32, dev, g)
        CAP.clear()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(tok).argmax(-1)
        corr = (pred[:, m["qpos"]] == tgt[:, m["qpos"]]).cpu().numpy()
        # write position = value token of the pair (2*lastpos+1); read = query key token
        lastpos = (a.P - 1) - m["lag"]
        feats, ys, lags = [], [], []
        for b in range(tok.shape[0]):
            for j in range(m["qpos"].shape[0]):
                tau = int(2 * lastpos[b, j] + 1); T = int(m["qpos"][j])
                per_layer = []
                for c in CAP:
                    sig, I = query_snr(c, b, tau, T)
                    per_layer.append(torch.log(sig ** 2 + 1e-12) - torch.log(I + 1e-12))
                feats.append(torch.stack(per_layer).cpu().numpy()); ys.append(corr[b, j]); lags.append(int(m["lag"][b, j]))
        X = np.array(feats); y = np.array(ys); lags = np.array(lags)
        best = X.reshape(len(X), -1).max(1)
        auc = roc_auc_score(y, best) if 0 < y.mean() < 1 else float("nan")
        auc_lag = roc_auc_score(y, -lags) if 0 < y.mean() < 1 else float("nan")
        # gate statistics by token type
        is_key = torch.zeros(tok.shape[1], dtype=torch.bool); is_key[0:2 * a.P:2] = True
        is_val = torch.zeros(tok.shape[1], dtype=torch.bool); is_val[1:2 * a.P:2] = True
        gst = []
        for li, c in enumerate(CAP):
            bk, bv = c["b"][:, is_key].mean((0, 1)).tolist(), c["b"][:, is_val].mean((0, 1)).tolist()
            al = c["g"][:, :2 * a.P].exp().mean((0, 1)).tolist()
            gst.append(dict(layer=li, beta_key=bk, beta_val=bv, alpha=al))
        name = re.sub(r".*/|\.pt", "", f)
        res[name] = dict(acc=float(y.mean()), auc_snr=float(auc), auc_lag=float(auc_lag), gates=gst,
                         d=args["head_dim"] or args["d"] // args["H"])
        print(f"{name}: acc={y.mean():.3f} AUC(logSNR)={auc:.3f} AUC(-lag)={auc_lag:.3f}")
        for s in gst:
            print("   L%d beta_key=%s beta_val=%s alpha=%s" % (s["layer"], np.round(s["beta_key"], 2),
                                                             np.round(s["beta_val"], 2), np.round(s["alpha"], 3)))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
