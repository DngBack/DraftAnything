import sys
sys.path.insert(0, '/home/bachdx2/DraftAnything/privacy-llm')
import pandas as pd, numpy as np
logit = lambda p: np.log(p / (1 - p)); expit = lambda x: 1 / (1 + np.exp(-x))
from privacy_llm.bench.io import stratified_sample
SP='/home/bachdx2/tmp/claude-49743/-home-bachdx2-DraftAnything/af62d038-ef07-4942-b45f-3a03a9a7fd2f/scratchpad/'
D = pd.read_pickle(SP+'D.pkl')
S = stratified_sample(D, 2000, ['state', 'level'], 0)
rng = np.random.default_rng(1)

def design(df, state):
    g = df[(df.state == state) & (df.level == 'L0')]
    return pd.factorize(g.policy_id)[0], pd.factorize(g.scenario + '|' + g.field)[0], pd.factorize(g.field)[0]

def power(state, df, delta, base=0.10, sp=1.0, spl=0.75, sc=0.5, sd=0.5, n_sim=400, n_boot=400):
    pol, cell, fld = design(df, state)
    P, Cn, F = pol.max() + 1, cell.max() + 1, fld.max() + 1
    b0 = logit(base); b1 = logit(base + delta) - b0
    hits = 0
    for _ in range(n_sim):
        u = rng.normal(0, sp, P); v = rng.normal(0, spl, P); w = rng.normal(0, sc, Cn); d = rng.normal(0, sd, F)
        eta0 = b0 + u[pol] + w[cell]
        eta2 = b0 + b1 + u[pol] + v[pol] + w[cell] + d[fld]   # d: description-specific L2 difficulty
        y0 = rng.random(len(pol)) < expit(eta0); y2 = rng.random(len(pol)) < expit(eta2)
        diff = y2.astype(float) - y0
        # policy-cluster bootstrap of the paired mean difference
        sums = np.bincount(pol, diff, P); cnt = np.bincount(pol, None, P)
        W = rng.multinomial(P, [1 / P] * P, size=n_boot)
        est = (W @ sums) / (W @ cnt)
        lo = np.percentile(est, 2.5)
        hits += lo > 0
    return hits / n_sim, P, len(pol)

for label, df in (('run_bench --sample 2000', S), ('full eval subset', D)):
    for state in ('Policy-Refusal', 'Consent-Disclosure', 'Safety-Refusal'):
        res = []
        for delta in (0.05, 0.10, 0.15):
            pw, P, n = power(state, df, delta)
            res.append(f'd={int(delta*100)}pt: {pw:.2f}')
        print(f'{label:24s} {state:19s} policies={P:3d} rows/level={n:5d} | ' + ' | '.join(res))
