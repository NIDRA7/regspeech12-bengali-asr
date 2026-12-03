# Table 15: Spearman correlations

| Relationship | Across 12 dialects | Across 2,132 utterances | Mean within-dialect rho |
|---|---|---|---|
| OOV rate vs WER | +0.32 (p = 0.308) | +0.15 (p < 0.001) | +0.25 |
| OOV rate vs deletion rate | +0.38 (p = 0.217) | +0.15 (p < 0.001) | -0.02 |
| Duration vs WER | -0.04 (p = 0.897) | +0.04 (p = 0.073) | +0.02 |
| Duration vs deletion rate | +0.01 (p = 0.966) | -0.03 (p = 0.243) | +0.03 |
| OOV rate vs change in deletions | +0.35 (p = 0.265) | +0.17 (p < 0.001) | +0.09 |

The "change in deletions" is the final deletion rate minus the greedy deletion rate.

The first column is recomputed by `reproduce.py` from the stored per-dialect values. The other two columns are the stored notebook output (`results/table15_spearman.csv`, exact p-values included); they need per-utterance OOV rates, durations and greedy predictions that are not in this repository. The code that produced them is `../code/analyses.py`.

Run: `pip install jiwer numpy pandas scipy` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py` (needs the repo folders `common` and `01_stage_wise_performance`).
