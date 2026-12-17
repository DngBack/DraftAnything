# Negative-context control for RCD

Component split; alpha chosen on development by mean accuracy, reported on test. RCD-unrelated replaces the alternative version with length-matched excerpts from an unrelated guideline (different connected component) labelled with the same publication year. Paired accuracy over 544 test pairs; CIs from 20,000 component bootstrap resamples, unadjusted.

| Model | Method | alpha | Current | Historical | Mean | Paired |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-4B (n=543) | route | 0 | 79.6 | 39.8 | 59.7 | 27.1 |
| Qwen3-4B (n=543) | cad | 1 | 79.0 | 46.2 | 62.6 | 33.7 |
| Qwen3-4B (n=543) | rcd | 6 | 76.6 | 55.1 | 65.8 | 46.8 |
| Qwen3-4B (n=543) | rcd_unrel | 32 | 72.4 | 49.0 | 60.7 | 35.5 |
| Qwen3-8B-FP8 (n=543) | route | 0 | 81.8 | 43.6 | 62.7 | 32.4 |
| Qwen3-8B-FP8 (n=543) | cad | 2 | 79.4 | 52.5 | 65.9 | 40.5 |
| Qwen3-8B-FP8 (n=543) | rcd | 4 | 81.0 | 58.7 | 69.9 | 52.7 |
| Qwen3-8B-FP8 (n=543) | rcd_unrel | 4 | 76.2 | 52.9 | 64.5 | 37.6 |
| OLMo-2-7B-FP8 (n=543) | route | 0 | 73.7 | 37.6 | 55.6 | 21.7 |
| OLMo-2-7B-FP8 (n=543) | cad | 3 | 65.2 | 43.6 | 54.4 | 25.6 |
| OLMo-2-7B-FP8 (n=543) | rcd | 16 | 64.1 | 50.5 | 57.3 | 39.0 |
| OLMo-2-7B-FP8 (n=543) | rcd_unrel | 12 | 65.2 | 45.3 | 55.2 | 26.9 |

| Model | Paired-accuracy contrast | Δ (pp) | 95% CI |
|---|---|---:|---|
| Qwen3-4B | rcd − rcd_unrel | +11.2 | [+7.5, +14.9] |
| Qwen3-4B | rcd_unrel − cad | +1.8 | [-1.3, +5.0] |
| Qwen3-4B | rcd_unrel − route | +8.5 | [+4.6, +12.5] |
| Qwen3-8B-FP8 | rcd − rcd_unrel | +15.1 | [+11.5, +18.8] |
| Qwen3-8B-FP8 | rcd_unrel − cad | -2.9 | [-6.2, +0.2] |
| Qwen3-8B-FP8 | rcd_unrel − route | +5.2 | [+1.5, +9.0] |
| OLMo-2-7B-FP8 | rcd − rcd_unrel | +12.2 | [+8.6, +15.7] |
| OLMo-2-7B-FP8 | rcd_unrel − cad | +1.3 | [-1.5, +4.1] |
| OLMo-2-7B-FP8 | rcd_unrel − route | +5.2 | [+1.4, +8.8] |
