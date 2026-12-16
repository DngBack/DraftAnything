"""Theory-optimal write strength beta* for the SAR span training distribution (alpha = 1).
Uses Theorem 1 with a finite past: SNR(m; n_past) for a stream of 2 writes per pair.
Objective: mean over P~U[16,256], query lag uniform, of log(1+SNR)."""
import numpy as np, json
def snr(m, npast, d, b):
    p = 1 - b / d; q = 1 - b * (2 - b) / d
    a = b * p ** m
    fut = (1 - q ** m) / (d * (1 - q))
    past = ((1 - b) ** 2 * p ** (2 * m) + q ** m - p ** (2 * m)) * (1 - q ** npast) / (d * (1 - q))
    return a ** 2 / (b ** 2 * (fut + past) + 1e-12)
betas = np.linspace(0.02, 1.0, 50); out = {}
for d in [32, 64, 128]:
    obj = []
    for b in betas:
        vals = []
        for P in range(16, 257, 8):
            W = 2 * P                       # writes (key + value tokens)
            tau = np.arange(0, W, 2) + 1    # value-token write positions
            m = W - 1 - tau; npast = tau
            vals.append(np.mean(np.log1p(snr(m, npast, d, b))))
        obj.append(np.mean(vals))
    bstar = betas[int(np.argmax(obj))]; out[d] = float(bstar)
    print(f"d={d}: beta*={bstar:.2f}")
json.dump(out, open('../results/beta_opt.json', 'w'))
