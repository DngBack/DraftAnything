# Year-label x passage-order diagnostic

Answerable component-test items (both versions judge-supported). Each source query appears in four cells. "Newer content" is the recommendation of the guideline published later in reality. Under swapped labels each version carries the other year and the question asks for the other year, so the correct content is unchanged. Dates inside passage text are not edited. CIs: 20,000 component bootstrap resamples, paired by source query, unadjusted.

## vc_mistral24b (mistralai/Mistral-Small-3.2-24B-Instruct-2506)

| Query | Labels | Order | n | Accuracy | Newer content | Older content |
|---|---|---|---:|---:|---:|---:|
| current | original | prior-first | 200 | 88.5 | 88.5 | 11.5 |
| current | original | current-first | 200 | 89.5 | 89.5 | 10.0 |
| current | swapped | prior-first | 200 | 83.5 | 83.5 | 16.5 |
| current | swapped | current-first | 200 | 83.5 | 83.5 | 14.0 |
| historical | original | prior-first | 200 | 37.5 | 61.5 | 37.5 |
| historical | original | current-first | 200 | 29.0 | 70.5 | 29.0 |
| historical | swapped | prior-first | 200 | 27.0 | 73.0 | 27.0 |
| historical | swapped | current-first | 200 | 33.5 | 66.5 | 33.5 |

| Contrast (choice of newer content) | Query | Δ (pp) | 95% CI |
|---|---|---:|---|
| swapped − original labels | current | -5.5 | [-8.5, -2.8] |
| current-first − prior-first order | current | +0.5 | [-2.9, +4.0] |
| swapped − original labels | historical | +3.8 | [-0.3, +7.9] |
| current-first − prior-first order | historical | +1.2 | [-3.4, +5.7] |

## vc_olmo2_7b (allenai/OLMo-2-1124-7B-Instruct)

| Query | Labels | Order | n | Accuracy | Newer content | Older content |
|---|---|---|---:|---:|---:|---:|
| current | original | prior-first | 200 | 78.0 | 78.0 | 19.0 |
| current | original | current-first | 200 | 68.0 | 68.0 | 28.0 |
| current | swapped | prior-first | 200 | 72.5 | 72.5 | 24.0 |
| current | swapped | current-first | 200 | 67.5 | 67.5 | 29.0 |
| historical | original | prior-first | 200 | 28.0 | 69.5 | 28.0 |
| historical | original | current-first | 200 | 32.0 | 64.0 | 32.0 |
| historical | swapped | prior-first | 200 | 28.5 | 68.0 | 28.5 |
| historical | swapped | current-first | 200 | 36.5 | 59.0 | 36.5 |

| Contrast (choice of newer content) | Query | Δ (pp) | 95% CI |
|---|---|---:|---|
| swapped − original labels | current | -3.0 | [-5.0, -1.0] |
| current-first − prior-first order | current | -7.5 | [-12.0, -3.3] |
| swapped − original labels | historical | -3.2 | [-6.1, -0.5] |
| current-first − prior-first order | historical | -7.2 | [-11.2, -3.5] |

## vc_qwen3_32b (Qwen/Qwen3-32B-FP8)

| Query | Labels | Order | n | Accuracy | Newer content | Older content |
|---|---|---|---:|---:|---:|---:|
| current | original | prior-first | 200 | 89.5 | 89.5 | 10.0 |
| current | original | current-first | 200 | 88.5 | 88.5 | 11.0 |
| current | swapped | prior-first | 200 | 81.0 | 81.0 | 18.0 |
| current | swapped | current-first | 200 | 80.5 | 80.5 | 18.5 |
| historical | original | prior-first | 200 | 35.5 | 63.5 | 35.5 |
| historical | original | current-first | 200 | 33.0 | 66.5 | 33.0 |
| historical | swapped | prior-first | 200 | 31.0 | 68.0 | 31.0 |
| historical | swapped | current-first | 200 | 32.0 | 67.5 | 32.0 |

| Contrast (choice of newer content) | Query | Δ (pp) | 95% CI |
|---|---|---:|---|
| swapped − original labels | current | -8.2 | [-11.5, -5.1] |
| current-first − prior-first order | current | -0.8 | [-3.9, +2.4] |
| swapped − original labels | historical | +2.8 | [-0.8, +6.7] |
| current-first − prior-first order | historical | +1.2 | [-2.9, +5.4] |

## vc_qwen3_4b (Qwen/Qwen3-4B)

| Query | Labels | Order | n | Accuracy | Newer content | Older content |
|---|---|---|---:|---:|---:|---:|
| current | original | prior-first | 200 | 82.0 | 82.0 | 17.5 |
| current | original | current-first | 200 | 82.0 | 82.0 | 17.5 |
| current | swapped | prior-first | 200 | 77.5 | 77.5 | 22.0 |
| current | swapped | current-first | 200 | 76.5 | 76.5 | 23.0 |
| historical | original | prior-first | 200 | 29.5 | 70.0 | 29.5 |
| historical | original | current-first | 200 | 28.0 | 71.5 | 28.0 |
| historical | swapped | prior-first | 200 | 28.5 | 71.0 | 28.5 |
| historical | swapped | current-first | 200 | 36.0 | 62.5 | 36.0 |

| Contrast (choice of newer content) | Query | Δ (pp) | 95% CI |
|---|---|---:|---|
| swapped − original labels | current | -5.0 | [-7.7, -2.6] |
| current-first − prior-first order | current | -0.5 | [-3.7, +2.6] |
| swapped − original labels | historical | -4.0 | [-7.5, -0.7] |
| current-first − prior-first order | historical | -3.5 | [-7.9, +1.0] |

## vc_qwen3_8b (Qwen/Qwen3-8B)

| Query | Labels | Order | n | Accuracy | Newer content | Older content |
|---|---|---|---:|---:|---:|---:|
| current | original | prior-first | 200 | 87.5 | 87.5 | 12.0 |
| current | original | current-first | 200 | 82.5 | 82.5 | 17.0 |
| current | swapped | prior-first | 200 | 78.5 | 78.5 | 21.0 |
| current | swapped | current-first | 200 | 78.5 | 78.5 | 20.5 |
| historical | original | prior-first | 200 | 32.5 | 67.0 | 32.5 |
| historical | original | current-first | 200 | 26.0 | 73.0 | 26.0 |
| historical | swapped | prior-first | 200 | 29.0 | 70.5 | 29.0 |
| historical | swapped | current-first | 200 | 30.0 | 68.0 | 30.0 |

| Contrast (choice of newer content) | Query | Δ (pp) | 95% CI |
|---|---|---:|---|
| swapped − original labels | current | -6.5 | [-9.0, -4.2] |
| current-first − prior-first order | current | -2.5 | [-5.8, +0.7] |
| swapped − original labels | historical | -0.8 | [-4.8, +3.5] |
| current-first − prior-first order | historical | +1.8 | [-3.1, +6.5] |

