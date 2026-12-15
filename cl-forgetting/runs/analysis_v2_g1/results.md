runs=10 points=131

Mean LOCO held-out R² (isotonic), averaged over ['task', 'optim', 'lr', 'bs']:

| axis | lr | tokens | budget | dW_fro | kl_task | kl_wiki | kl_harm | kl_harm_first | sigma_gen | kfac_gen | sigma_saf | kfac_saf | overlap_saf_k8 | refdir_drift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fact | -1.47 | -0.53 | -0.41 | -0.57 | -2.07 | 0.06 | 0.07 | 0.06 | -0.34 | -0.37 | -0.18 | 0.06 | 0.13 | -0.60 |
| reasoning | -1.06 | -1.06 | -1.15 | -0.99 | -2.93 | -1.24 | -1.25 | -1.55 | -1.10 | -1.03 | -1.11 | -1.19 | -1.36 | -1.47 |
| safety | -0.13 | 0.05 | 0.20 | 0.21 | -0.08 | 0.55 | 0.40 | 0.89 | 0.24 | 0.14 | 0.44 | 0.67 | 0.68 | -0.01 |
| lm_general | -0.06 | 0.70 | 0.81 | 0.89 | 0.79 | 0.91 | 0.75 | 0.75 | 0.90 | 0.67 | 0.91 | 0.91 | 0.88 | 0.91 |

| axis | best shape counts (vs kfac_gen) |
|---|---|
| fact | {'power': 2, 'linear': 5, 'sigmoid': 3} |
| reasoning | {'linear': 2, 'power': 4, 'sigmoid': 4} |
| safety | {'power': 6, 'sigmoid': 3, 'linear': 1} |
| lm_general | {'sigmoid': 5, 'power': 5} |
