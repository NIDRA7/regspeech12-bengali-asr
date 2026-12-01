# 4.4.4 Per-dialect confidence intervals (Table 9)

WER and CER of the final system for each dialect with 95% bootstrap CIs. Dialects with few test utterances (Comilla 32, Noakhali 28) have wide intervals.

Run: `pip install jiwer numpy pandas scipy` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py` (uses `../stats_utils.py`, `../paper_values.py`, `../results/`, and the predictions in `01_stage_wise_performance` / `02_normalization_and_decoding_choices`).
