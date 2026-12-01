# 4.4.5 Dialect-level tests (Table 10)

Each dialect is one observation. Paired t-test, Wilcoxon signed-rank test and a bootstrap CI (resampling the 12 dialects) for the same components as Table 8. The smallest possible Wilcoxon p with 12 dialects is 4.88e-4 (all 12 changed in the same direction).
This script uses the stored per-dialect WERs in `../results/stats_point_estimates.json`.

Run: `pip install jiwer numpy pandas scipy` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py` (uses `../stats_utils.py`, `../paper_values.py`, `../results/`, and the predictions in `01_stage_wise_performance` / `02_normalization_and_decoding_choices`).
