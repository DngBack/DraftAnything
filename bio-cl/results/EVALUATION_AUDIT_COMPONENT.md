# Evaluation audit

Retrospective analysis with component dev/test membership and hyperparameters reselected on its dev set. Score averages current and historical accuracy.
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
| TempoMed | Qwen3-4B | 3.17 | [1.02, 5.34] | 0.0038 | 0.0114 | 0.016 | 193 |
| TempoMed | Qwen3-8B | 6.16 | [3.69, 8.67] | 5e-05 | 0.00315 | 0.00315 | 193 |
| TempoMed | Qwen3-14B | 3.35 | [1.81, 4.97] | 0.0002 | 0.00315 | 0.00315 | 193 |
| TempoMed | Qwen3-32B | 5.71 | [3.45, 7.84] | 5e-05 | 0.00315 | 0.00315 | 193 |
| TempoMed | OLMo-2-13B | 7.97 | [5.92, 10.08] | 5e-05 | 0.00315 | 0.00315 | 193 |
| TempoMed | Mistral-24B | 4.34 | [2.06, 6.83] | 0.00035 | 0.00315 | 0.00315 | 193 |
| TempoMed | Phi-4 | 2.74 | [1.06, 4.48] | 0.0015 | 0.006 | 0.0062 | 193 |
| TempoMed answerable | Qwen3-4B | 5.67 | [2.96, 8.53] | 0.00025 | 0.00315 | 0.00315 | 118 |
| TempoMed answerable | Qwen3-8B | 4.47 | [2.20, 6.84] | 0.0005 | 0.00315 | 0.00315 | 118 |
| TempoMed answerable | Qwen3-14B | 6.27 | [3.07, 9.54] | 0.0001 | 0.00315 | 0.00315 | 118 |
| TempoMed answerable | Qwen3-32B | 7.63 | [4.65, 10.73] | 5e-05 | 0.00315 | 0.00315 | 118 |
| TempoMed answerable | OLMo-2-13B | 7.11 | [3.86, 10.51] | 0.00015 | 0.00315 | 0.00315 | 118 |
| TempoMed answerable | Mistral-24B | 9.15 | [6.27, 12.19] | 5e-05 | 0.00315 | 0.00315 | 118 |
| TempoMed answerable | Phi-4 | 6.02 | [2.93, 9.27] | 0.0002 | 0.00315 | 0.00315 | 118 |
| DriftMed-Versioned | Qwen3-4B | 7.99 | [5.97, 10.01] | 5e-05 | 0.00315 | 0.00315 | 129 |
| DriftMed-Versioned | Qwen3-8B | 2.19 | [0.17, 4.22] | 0.0393 | 0.0393 | 0.0393 | 129 |
| DriftMed-Versioned | Qwen3-14B | 6.32 | [4.35, 8.36] | 5e-05 | 0.00315 | 0.00315 | 129 |
| DriftMed-Versioned | Qwen3-32B | 9.07 | [6.87, 11.34] | 5e-05 | 0.00315 | 0.00315 | 129 |
| DriftMed-Versioned | OLMo-2-13B | 19.95 | [17.67, 22.19] | 5e-05 | 0.00315 | 0.00315 | 129 |
| DriftMed-Versioned | Mistral-24B | 5.82 | [3.93, 7.80] | 5e-05 | 0.00315 | 0.00315 | 129 |
| DriftMed-Versioned | Phi-4 | 1.96 | [0.41, 3.58] | 0.0157 | 0.0315 | 0.0315 | 129 |
