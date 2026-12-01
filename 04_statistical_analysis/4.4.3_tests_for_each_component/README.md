# 4.4.3 Tests for each component (Table 8)

Paired change in macro and micro WER (percentage points) with 95% bootstrap CIs and the Wilcoxon p-value, for fine-tuning, LM decoding, dialect-aware LM, n-gram order, overall, beam width and the two normalization steps.

Run: `pip install jiwer numpy pandas scipy` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py` (uses `../stats_utils.py`, `../paper_values.py`, `../results/`, and the predictions in `01_stage_wise_performance` / `02_normalization_and_decoding_choices`).
