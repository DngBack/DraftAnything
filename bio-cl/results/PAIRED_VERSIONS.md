# TempoMed paired queries

Retrospective analysis on the component test split. Full-dev settings apply to both subsets.
New/New and Old/Old count repeated choices under both-version prompting. Joint accuracy requires both answers correct. CIs use 20,000 paired component resamples, seed 2027, with no multiplicity adjustment.

## All (544 pairs, 162 components)

| Model | New/New | Old/Old | Both | Route | CAD | RCD | Gain (pp) | 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-4B | 66.5 | 18.4 | 8.1 | 27.0 | 33.6 | 46.7 | 13.1 | [9.6, 16.6] |
| Qwen3-8B | 59.9 | 18.6 | 11.9 | 32.0 | 35.1 | 52.0 | 16.9 | [13.2, 20.6] |
| Qwen3-14B | 64.3 | 16.2 | 14.5 | 32.4 | 40.1 | 48.0 | 7.9 | [5.3, 10.7] |
| Qwen3-32B | 64.7 | 14.9 | 14.5 | 34.7 | 42.1 | 55.1 | 13.1 | [9.8, 16.5] |
| OLMo-2-13B | 63.2 | 22.8 | 4.0 | 23.9 | 27.4 | 38.8 | 11.4 | [8.6, 14.3] |
| Mistral-24B | 60.8 | 14.7 | 15.4 | 34.0 | 34.0 | 47.1 | 13.1 | [8.9, 17.5] |
| Phi-4 | 62.9 | 14.0 | 17.3 | 34.0 | 39.7 | 47.6 | 7.9 | [4.9, 11.1] |

## Judge-supported (200 pairs, 103 components)

| Model | New/New | Old/Old | Both | Route | CAD | RCD | Gain (pp) | 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-4B | 69.5 | 17.0 | 12.5 | 48.5 | 61.0 | 75.0 | 14.0 | [8.7, 19.7] |
| Qwen3-8B | 66.5 | 11.5 | 21.0 | 56.0 | 60.5 | 78.5 | 18.0 | [12.4, 23.8] |
| Qwen3-14B | 65.0 | 10.5 | 24.5 | 57.5 | 67.0 | 78.5 | 11.5 | [6.5, 16.9] |
| Qwen3-32B | 63.0 | 9.5 | 26.0 | 56.5 | 71.5 | 85.0 | 13.5 | [8.1, 19.2] |
| OLMo-2-13B | 67.0 | 21.5 | 9.0 | 45.5 | 52.5 | 62.5 | 10.0 | [4.8, 15.5] |
| Mistral-24B | 61.5 | 11.5 | 26.0 | 58.0 | 58.0 | 81.0 | 23.0 | [16.6, 30.2] |
| Phi-4 | 59.5 | 9.0 | 29.5 | 56.0 | 66.0 | 75.0 | 9.0 | [4.3, 14.0] |

## Free-form sensitivity

Legacy test after excluding all components seen in legacy dev and all invalid pairs. 206 pairs in 101 components. Different sample from MCQ. Fixed generation settings. Agreement with judge references only.

| Generator / judge | Both | Route | CAD | RCD | RCD minus CAD (pp) | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| 8B / Qwen | 17.0 | 25.7 | 28.2 | 29.1 | 1.0 | [-3.4, 5.6] |
| 14B / Qwen | 22.8 | 32.0 | 30.6 | 31.1 | 0.5 | [-4.5, 5.2] |
| 8B / Mistral | 17.0 | 23.8 | 27.7 | 25.2 | -2.4 | [-6.9, 1.9] |
