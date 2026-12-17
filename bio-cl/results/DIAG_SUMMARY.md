# TempoMed diagnostics, all models (bf16 paper configuration)

Hist newer: share of historical answers choosing the newer content across the four label/order cells (200 judge-supported pairs). Swap/order: change in that share (component bootstrap 95% CI). Dating probe: order-debiased accuracy, all / 2025+ revisions. Negative control: paired accuracy of CAD / RCD with unrelated negative / RCD, and RCD minus unrelated.

| Model | Hist newer | Label swap Δ | Newer-first Δ | Probe options | Probe passages | CAD / unrel / RCD | RCD − unrel |
|---|---:|---|---|---|---|---|---|
| Qwen3-4B | 68.8 | -4.0 [-7.5, -0.7] | -3.5 [-7.9, +1.0] | 68.0 / 68.0 | 64.9 / 64.8 | 33.7 / 35.5 / 46.8 | +11.2 [+7.5, +14.9] |
| Qwen3-8B | 69.6 | -0.8 [-4.8, +3.5] | +1.8 [-3.1, +6.5] | 72.8 / 71.2 | 68.3 / 76.8 | 35.2 / 38.9 / 52.1 | +13.3 [+9.9, +16.8] |
| Qwen3-14B | 68.0 | +5.0 [+2.1, +8.1] | -2.5 [-6.8, +1.5] | 73.0 / 71.2 | 67.6 / 77.6 | 40.1 / 40.3 / 48.1 | +7.7 [+4.7, +11.2] |
| Qwen3-32B | 66.4 | +2.8 [-0.8, +6.7] | +1.2 [-2.9, +5.4] | 74.3 / 76.0 | 72.6 / 82.4 | 42.2 / 40.1 / 55.2 | +15.1 [+11.1, +19.3] |
| OLMo-2-7B | 65.1 | -3.2 [-6.1, -0.5] | -7.2 [-11.2, -3.5] | 72.8 / 72.8 | 57.5 / 64.8 | – | – |
| OLMo-2-13B | 65.9 | -3.2 [-6.5, -0.3] | -0.8 [-4.8, +3.4] | 72.4 / 78.4 | 67.1 / 71.2 | 27.4 / 31.3 / 38.9 | +7.6 [+4.8, +10.5] |
| Mistral-24B | 67.9 | +3.8 [-0.3, +7.9] | +1.2 [-3.4, +5.7] | 76.6 / 72.8 | 78.9 / 84.8 | 34.1 / 34.1 / 47.1 | +13.1 [+8.9, +17.6] |
| Phi-4 | 64.1 | +1.8 [-2.6, +5.8] | +2.8 [-1.1, +6.5] | 73.5 / 73.6 | 72.9 / 79.2 | 39.8 / 40.1 / 47.7 | +7.6 [+4.5, +10.7] |
