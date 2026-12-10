"""LatentVault: excess leakage beyond the authorized output (docs/LATENTVAULT_PLAN.md, docs/LATENTVAULT_SPEC.md).

Sub-modules are pure (no I/O at import time):
    pri_data      the three PrivacyRestore datasets in one schema
    ddxplus       DDXPlus conditions (ICD-10, severity) -> coarse authorized outputs
    leakage       recall@|S|, AUC, bit gains, conditional entropy bounds, bootstrap CIs
    privacyrestore  noise mechanisms of PrivacyRestore (released code vs paper) and codebook helpers
    attacks       A1 conditional probes, A2 codebook decomposition
    baselines     client-side local solvers
"""
