"""Monte-Carlo check of closed-form forgetting laws for fast-weight memories.

Memory update (gated delta rule, GDN form):
    S_t = alpha * S_{t-1} (I - beta k_t k_t^T) + beta v_t k_t^T
Linear attention:  S_t = S_{t-1} + v_t k_t^T
Keys: i.i.d. uniform on the unit sphere in R^d. Values: i.i.d. N(0, I_dv / dv).

For an item written at time tau and read at T = tau + m we measure
    a(m)   = E<S_T k_tau, v_tau> / E||v||^2           (signal coefficient)
    n(m)   = E||S_T k_tau - a v_tau||^2 / E||v||^2   (crosstalk)
    SNR(m) = a^2 / n
"""
import argparse, json, math
import torch


def simulate(d, dv, T, beta, alpha, trials, rule, device):
    g = torch.Generator(device=device).manual_seed(0)
    k = torch.randn(trials, T, d, generator=g, device=device)
    k = k / k.norm(dim=-1, keepdim=True)
    v = torch.randn(trials, T, dv, generator=g, device=device) / math.sqrt(dv)
    S = torch.zeros(trials, dv, d, device=device)
    for t in range(T):
        kt, vt = k[:, t], v[:, t]
        if rule == "linear":
            S = S + vt[:, :, None] * kt[:, None, :]
        else:
            Sk = torch.einsum("bij,bj->bi", S, kt)
            S = alpha * (S - beta * Sk[:, :, None] * kt[:, None, :]) + beta * vt[:, :, None] * kt[:, None, :]
    R = torch.einsum("bij,btj->bti", S, k)          # readouts of every past key at time T
    V = (v ** 2).sum(-1).mean()
    a = (R * v).sum(-1).mean(0) / V                  # per position tau
    n = ((R - a[None, :, None] * v) ** 2).sum(-1).mean(0) / V
    m = torch.arange(T - 1, -1, -1, device=device)   # lag of position tau
    return m.cpu(), a.cpu(), n.cpu()


def theory_delta(m, d, beta, alpha):
    """Large-d closed form (stationary past) for the gated delta rule."""
    p = alpha * (1 - beta / d)
    q = alpha ** 2 * (1 - beta * (2 - beta) / d)
    pm2 = p ** (2 * m)
    qm = q ** m
    a = beta * p ** m
    fut = (1 - qm) / (d * (1 - q))
    past = alpha ** 2 * ((1 - beta) ** 2 * pm2 + qm - pm2) / (d * (1 - q))
    n = beta ** 2 * (fut + past)
    return a, n, a ** 2 / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--T", type=int, default=600)
    ap.add_argument("--trials", type=int, default=4000)
    ap.add_argument("--out", default="../results/theory_sim.json")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = []
    for rule, beta, alpha in [("delta", 1.0, 1.0), ("delta", 0.5, 1.0), ("delta", 0.25, 1.0),
                              ("delta", 1.0, 0.99), ("delta", 0.5, 0.995), ("linear", None, None)]:
        m, a, n = simulate(args.d, 32, args.T, beta, alpha, args.trials, rule, dev)
        row = {"rule": rule, "beta": beta, "alpha": alpha, "m": m.tolist(),
               "a_sim": a.tolist(), "n_sim": n.tolist()}
        if rule == "delta":
            mt = m.double()
            at, nt, st = theory_delta(mt, args.d, beta, alpha)
            row.update(a_th=at.tolist(), n_th=nt.tolist())
            sel = [0, 8, 32, 64, 128, 256]
            msg = " ".join(f"m={int(m[-1-i] if False else mt[(mt==i).nonzero()[0,0]].item())}:"
                           f"{(a[(mt==i)]**2/n[(mt==i)]).item():.3f}/{st[(mt==i)].item():.3f}" for i in sel)
            print(rule, beta, alpha, "SNR sim/theory", msg)
        else:
            snr = (a ** 2 / n)
            print("linear SNR (sim) mean", snr.mean().item(), "theory d/(T-1)=", args.d / (args.T - 1))
        res.append(row)
    json.dump({"d": args.d, "T": args.T, "res": res}, open(args.out, "w"))
