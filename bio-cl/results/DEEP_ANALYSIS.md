# Deep analysis (exploratory, post hoc)

Component test split, 544 matched pairs (200 judge-supported).

## 1. Where RCD still fails

| Model | RCD paired | Only current wrong | Only historical wrong | Both wrong | Wrong historical picks newer | Route historical picks newer | Oracle(route, RCD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | 46.7 | 8.3 | 29.8 | 15.3 | 64 | 50.4 | 48.2 |
| Qwen3-8B | 52.0 | 6.2 | 30.0 | 11.8 | 65 | 48.3 | 54.2 |
| Qwen3-14B | 48.0 | 7.5 | 34.0 | 10.5 | 74 | 50.9 | 49.4 |
| Qwen3-32B | 55.1 | 6.8 | 25.6 | 12.5 | 59 | 49.3 | 59.9 |
| OLMo-2-13B | 38.8 | 9.9 | 37.1 | 14.2 | 65 | 48.7 | 40.6 |
| Mistral-24B | 47.1 | 7.4 | 36.6 | 9.0 | 68 | 48.2 | 50.6 |
| Phi-4 | 47.6 | 6.8 | 37.3 | 8.3 | 79 | 50.9 | 48.9 |

## 2. Natural experiment: guideline year relative to model training

Closed-book and options-only preference for the newer recommendation (current query), by year of the newer guideline. Most 2025 guidelines postdate the training data of these models.

| Model | 0-2022: closed / options-only (n) | 2023-2024: closed / options-only (n) | 2025-2030: closed / options-only (n) |
|---|---:|---:|---:|
| Qwen3-4B | 72 / 70 (316) | 68 / 68 (131) | 73 / 66 (97) |
| Qwen3-8B | 76 / 71 (316) | 69 / 63 (131) | 76 / 76 (97) |
| Qwen3-14B | 75 / 72 (316) | 69 / 73 (131) | 79 / 69 (97) |
| Qwen3-32B | 78 / 71 (316) | 73 / 71 (131) | 79 / 71 (97) |
| OLMo-2-13B | 72 / 72 (316) | 66 / 63 (131) | 69 / 66 (97) |
| Mistral-24B | 76 / 71 (316) | 72 / 73 (131) | 84 / 71 (97) |
| Phi-4 | 76 / 72 (316) | 73 / 70 (131) | 79 / 73 (97) |

## 3. Dating probe: which of two texts is from the newer version?

No vignette, no evidence, no years. Order-debiased (average over both orders). Options are GPT-written benchmark options; passages are authentic guideline excerpts with four-digit years masked.

| Text | Model | All | 0-2022 | 2023-2024 | 2025-2030 |
|---|---|---:|---:|---:|---:|
| options | Qwen3-4B | 68.0 | 70.2 | 62.0 | 68.0 |
| options | Qwen3-8B (FP8) | 73.2 | 72.8 | 75.3 | 72.0 |
| passages | Qwen3-4B | 64.9 | 66.3 | 61.2 | 64.8 |
| passages | Qwen3-8B (FP8) | 68.1 | 64.2 | 70.3 | 78.4 |

## 4. What predicts a historical answer that follows the newer recommendation?

AUC over component-test pairs. Outcome: newer recommendation chosen for the historical query.

| Model | Evidence | Rate | Dating probe (options) | Closed-book margin | Options-only margin |
|---|---|---:|---:|---:|---:|
| Qwen3-4B | prior | 50.4 | 0.63 | 0.82 | 0.75 |
| Qwen3-4B | both | 66.9 | 0.64 | 0.80 | 0.75 |
| Qwen3-8B | prior | 48.3 | 0.62 | 0.83 | 0.75 |
| Qwen3-8B | both | 61.2 | 0.59 | 0.77 | 0.73 |

## 5. Directional asymmetry of evidence following

Single-version evidence that conflicts with the closed-book belief. Update: current query, current evidence, belief favours the prior option. Regress: historical query, prior evidence, belief favours the current option. Matched: weighted over quartiles of the closed-book margin. Confounded by vignettes written for the newer answer.

| Model | Update follows (all) | Regress follows (all) | Gap all | Gap answerable | Gap margin-matched |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B | 55 | 27 | +28 | +35 | +20 |
| Qwen3-8B | 52 | 32 | +21 | +34 | +12 |
| Qwen3-14B | 63 | 31 | +32 | +39 | +22 |
| Qwen3-32B | 64 | 34 | +30 | +38 | +20 |
| OLMo-2-13B | 47 | 25 | +22 | +23 | +14 |
| Mistral-24B | 58 | 33 | +25 | +38 | +8 |
| Phi-4 | 70 | 32 | +38 | +41 | +23 |

## 6. Does the RCD gain grow with overlap between versions?

Jaccard overlap of word sets (4+ letters) between the two versions' excerpts, tertiles. Paired-accuracy gain of RCD over CAD.

| Model | Low | Mid | High |
|---|---:|---:|---:|
| Qwen3-4B | +13.2 | +11.6 | +14.4 |
| Qwen3-8B | +18.7 | +15.5 | +16.6 |
| Qwen3-14B | +7.7 | +6.6 | +9.4 |
| Qwen3-32B | +11.5 | +15.5 | +12.2 |
| OLMo-2-13B | +13.7 | +11.0 | +9.4 |
| Mistral-24B | +9.9 | +13.3 | +16.0 |
| Phi-4 | +3.8 | +8.8 | +11.0 |
