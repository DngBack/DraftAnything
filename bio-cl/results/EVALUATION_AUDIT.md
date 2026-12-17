# Evaluation audit

Retrospective analysis with pmid dev/test membership and hyperparameters reselected on its dev set. Score averages current and historical accuracy.
Bootstrap resamples whole guidelines. Randomization swaps method identities jointly within each guideline. Holm covers all 63 comparisons.
Component sensitivity groups connected current/prior PMID chains. Cluster inference alone does not repair dev/test overlap. The component split additionally isolates all linked guideline versions before retuning.

## Split audit

```json
{
  "pmid": {
    "items": {
      "dev": 258,
      "test": 463
    },
    "shared_current_pmids": 0,
    "shared_any_pmids": 16,
    "shared_components": 15
  },
  "legacy-evidence": {
    "items": {
      "dev": 256,
      "test": 465
    },
    "shared_current_pmids": 88,
    "shared_any_pmids": 178,
    "shared_components": 87
  },
  "component": {
    "items": {
      "dev": 159,
      "test": 562
    },
    "shared_current_pmids": 0,
    "shared_any_pmids": 0,
    "shared_components": 0
  }
}
```

## RCD versus CAD

| Testbed | Model | Gain (pp) | 95% cluster CI | p | Holm p | Component Holm p | Groups |
|---|---|---:|---|---:|---:|---:|---:|
| TempoMed | Qwen3-4B | 3.88 | [1.36, 6.50] | 0.0035 | 0.021 | 0.0237 | 178 |
| TempoMed | Qwen3-8B | 5.16 | [3.08, 7.32] | 5e-05 | 0.00315 | 0.00315 | 178 |
| TempoMed | Qwen3-14B | 6.83 | [4.67, 9.00] | 5e-05 | 0.00315 | 0.00315 | 178 |
| TempoMed | Qwen3-32B | 6.82 | [4.38, 9.29] | 5e-05 | 0.00315 | 0.00315 | 178 |
| TempoMed | OLMo-2-13B | 5.63 | [3.50, 7.87] | 5e-05 | 0.00315 | 0.00315 | 178 |
| TempoMed | Mistral-24B | 4.41 | [1.16, 7.86] | 0.00805 | 0.0402 | 0.0577 | 178 |
| TempoMed | Phi-4 | 2.27 | [-0.18, 4.68] | 0.0648 | 0.0787 | 0.0787 | 178 |
| TempoMed answerable | Qwen3-4B | 6.25 | [3.51, 9.20] | 0.00015 | 0.00315 | 0.00315 | 104 |
| TempoMed answerable | Qwen3-8B | 5.10 | [2.46, 7.80] | 0.0011 | 0.0088 | 0.0076 | 104 |
| TempoMed answerable | Qwen3-14B | 4.81 | [2.30, 7.51] | 0.00055 | 0.0055 | 0.0055 | 104 |
| TempoMed answerable | Qwen3-32B | 6.50 | [3.32, 9.67] | 0.00045 | 0.00495 | 0.00315 | 104 |
| TempoMed answerable | OLMo-2-13B | 5.67 | [2.64, 8.93] | 0.00075 | 0.00675 | 0.0063 | 104 |
| TempoMed answerable | Mistral-24B | 7.71 | [4.92, 10.67] | 5e-05 | 0.00315 | 0.00315 | 104 |
| TempoMed answerable | Phi-4 | 5.86 | [2.35, 9.26] | 0.00215 | 0.015 | 0.0161 | 104 |
| DriftMed-Versioned | Qwen3-4B | 7.99 | [5.97, 10.01] | 5e-05 | 0.00315 | 0.00315 | 129 |
| DriftMed-Versioned | Qwen3-8B | 2.19 | [0.17, 4.22] | 0.0393 | 0.0787 | 0.0787 | 129 |
| DriftMed-Versioned | Qwen3-14B | 6.32 | [4.35, 8.36] | 5e-05 | 0.00315 | 0.00315 | 129 |
| DriftMed-Versioned | Qwen3-32B | 9.07 | [6.87, 11.34] | 5e-05 | 0.00315 | 0.00315 | 129 |
| DriftMed-Versioned | OLMo-2-13B | 19.95 | [17.67, 22.19] | 5e-05 | 0.00315 | 0.00315 | 129 |
| DriftMed-Versioned | Mistral-24B | 5.82 | [3.93, 7.80] | 5e-05 | 0.00315 | 0.00315 | 129 |
| DriftMed-Versioned | Phi-4 | 1.96 | [0.41, 3.58] | 0.0157 | 0.0472 | 0.0577 | 129 |
