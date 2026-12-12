"""Two-segment forgetting in a gated delta-rule memory: simulation vs. theory.

Segment i: keys uniform on unit sphere of an r-dim subspace U_i of R^d, targets v = W_i k.
U_2 has all r principal angles to U_1 equal to theta (c = cos theta).
W_2 = rho W_1 + sqrt(1-rho^2) G.   Learn L1 steps on seg1, then L2 steps on seg2.
Forgetting F = loss_1(after seg2) normalised by E||W k||^2 (loss of the zero predictor).

Infinite-L, alpha=1 theory:  F_inf = c^2 + c^4 (1 - 2 rho).
Finite-L / decay mean-field theory: computed by exact second-moment recursion on the
(r + r)-dim block structure (see moment_theory below).
"""
import argparse, json, math
import torch


def make_subspaces(d, r, c, device):
    E = torch.eye(d, device=device)
    U1 = E[:, :r]
    U2 = c * E[:, :r] + math.sqrt(max(0.0, 1 - c * c)) * E[:, r:2 * r]
    return U1, U2


def run(d, dv, r, c, rho, L1, L2, beta, alpha, trials, device, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    U1, U2 = make_subspaces(d, r, c, device)
    W1 = torch.randn(trials, dv, d, generator=g, device=device) / math.sqrt(dv * r) * math.sqrt(r)
    G = torch.randn(trials, dv, d, generator=g, device=device) / math.sqrt(dv)
    W2 = rho * W1 + math.sqrt(1 - rho * rho) * G
    S = torch.zeros(trials, dv, d, device=device)

    def keys(U, n):
        z = torch.randn(trials, n, U.shape[1], generator=g, device=device)
        z = z / z.norm(dim=-1, keepdim=True)
        return z @ U.T

    def step_seq(S, K, W):
        for t in range(K.shape[1]):
            k = K[:, t]
            v = torch.einsum("bij,bj->bi", W, k)
            Sk = torch.einsum("bij,bj->bi", S, k)
            S = alpha * (S - beta * Sk[:, :, None] * k[:, None, :]) + beta * v[:, :, None] * k[:, None, :]
        return S

    def loss(S, U, W):
        K = keys(U, 256)
        err = torch.einsum("bij,bnj->bni", S - W, K)
        base = torch.einsum("bij,bnj->bni", W, K)
        return ((err ** 2).sum(-1).mean() / (base ** 2).sum(-1).mean()).item()

    S = step_seq(S, keys(U1, L1), W1)
    l1_before = loss(S, U1, W1)
    S = step_seq(S, keys(U2, L2), W2)
    return dict(l1_before=l1_before, l1_after=loss(S, U1, W1), l2_after=loss(S, U2, W2))


def theory_inf(c, rho):
    return c ** 2 + c ** 4 * (1 - 2 * rho)


def moment_theory(r, c, rho, L1, L2, beta, alpha):
    """Mean-field theory for finite L and decay.

    Work in the 2r-dim span of U1 + U2 with an orthonormal basis; by symmetry every quantity
    reduces to 2x2 'angle blocks' (one per principal angle), so we track a 2x2 mean matrix
    M = E[S] restricted to a block (in units of W rows) and a 2x2 second-moment matrix.
    For losses we use the Gaussian/isotropic closure:
        E[(I-b kk^T) X (I-b kk^T)] = X - (b/r)(PX+XP) + b^2 (2 PXP + tr(PX) P)/(r(r+2))
    applied blockwise (exact for the mean, closure for 2nd moment).
    Returns predicted (l1_after, l2_after).
    """
    s = math.sqrt(max(0.0, 1 - c * c))
    u1 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    u2 = torch.tensor([c, s], dtype=torch.float64)
    P1, P2 = torch.outer(u1, u1), torch.outer(u2, u2)
    I = torch.eye(2, dtype=torch.float64)
    # Track the joint second moment of [D = S - 0] via Q = E[S^T S] (2x2 per block, per dv unit)
    # and cross moments with W1, W2:  C1 = E[W1^T S], C2 = E[W2^T S]  (in units of sigma^2 * dv).
    # E[W1^T W1] = I, E[W2^T W2] = I, E[W1^T W2] = rho I.
    Q = torch.zeros(2, 2, dtype=torch.float64)
    C1 = torch.zeros(2, 2, dtype=torch.float64)
    C2 = torch.zeros(2, 2, dtype=torch.float64)
    Wcorr = {1: {1: 1.0, 2: rho}, 2: {1: rho, 2: 1.0}}

    def E_sandwich(X, P):
        return X - beta / r * (P @ X + X @ P) + beta ** 2 * (2 * P @ X @ P + r * torch.trace(P @ X) * P) / (r * (r + 2))

    def step(Q, C1, C2, P, i):
        # S' = a S (I - b kk^T) + b W_i kk^T  ;  kk^T has mean P/r, 4th moment closure as above
        a, b = alpha, beta
        Ci = C1 if i == 1 else C2
        # E[S'^T S'] = a^2 E[(I-bkk)S^T S(I-bkk)] + 2 a b sym(E[(I-bkk) S^T W_i kk]) + b^2 E[kk W^T W kk]
        Qn = a * a * E_sandwich(Q, P)
        # E[(I - b kk^T) Ci^T kk^T] with Ci^T = E[S^T W_i]:
        CiT = Ci.T
        cross = CiT @ P / r - b * (2 * P @ CiT @ P + r * torch.trace(P @ CiT) * P) / (r * (r + 2))
        Qn = Qn + a * b * (cross + cross.T)
        Qn = Qn + b * b * P / r  # E[k k^T W^T W k k^T] = P/r (unit-norm k, isotropic W)
        # cross moments with W_j:  E[W_j^T S'] = a E[W_j^T S](I - b P/r) + b corr(j,i) P/r
        C1n = a * C1 @ (I - b * P / r) + b * Wcorr[1][i] * P / r
        C2n = a * C2 @ (I - b * P / r) + b * Wcorr[2][i] * P / r
        return Qn, C1n, C2n

    for _ in range(L1):
        Q, C1, C2 = step(Q, C1, C2, P1, 1)
    for _ in range(L2):
        Q, C1, C2 = step(Q, C1, C2, P2, 2)

    def loss(P, C, ):
        # E||(S - W) k||^2 / E||W k||^2 with k ~ P/r :  tr(P (Q - C - C^T + I)) / tr(P)
        return (torch.trace(P @ (Q - C - C.T + I)) / torch.trace(P)).item()

    return loss(P1, C1), loss(P2, C2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../results/segment_theory.json")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d, dv, r, trials = 64, 16, 16, 512
    res = []
    # (1) infinite-L check across similarity
    for lam in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        c, rho = math.sqrt(lam), lam
        sim = run(d, dv, r, c, rho, 400, 400, 1.0, 1.0, trials, dev)
        th = theory_inf(c, rho)
        mt = moment_theory(r, c, rho, 400, 400, 1.0, 1.0)
        print(f"lam={lam:.1f} F_sim={sim['l1_after']:.3f} F_inf={th:.3f} F_moment={mt[0]:.3f}")
        res.append(dict(exp="coupled", lam=lam, sim=sim, th_inf=th, th_mom=mt))
    # (2) finite L2 + decay grid
    for alpha in [1.0, 0.99, 0.97]:
        for L2 in [8, 32, 128]:
            for beta in [0.5, 1.0]:
                c, rho = math.sqrt(0.5), 0.0
                sim = run(d, dv, r, c, rho, 400, L2, beta, alpha, trials, dev)
                mt = moment_theory(r, c, rho, 400, L2, beta, alpha)
                print(f"a={alpha} L2={L2} b={beta}: sim l1={sim['l1_after']:.3f} l2={sim['l2_after']:.3f} | "
                      f"theory l1={mt[0]:.3f} l2={mt[1]:.3f}")
                res.append(dict(exp="grid", alpha=alpha, L2=L2, beta=beta, sim=sim, th_mom=mt))
    json.dump(res, open(args.out, "w"))
