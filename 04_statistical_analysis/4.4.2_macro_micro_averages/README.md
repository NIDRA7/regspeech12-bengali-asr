# 4.4.2 Macro and micro averages (Table 7)

Macro WER, micro WER, macro CER and micro CER with 95% bootstrap CIs for zero-shot, greedy, global 4-gram, dialect-aware 4-gram and global 5-gram (final), BnUnicode scoring.
Final system: macro WER 71.8 [71.1, 72.6], micro WER 74.4 [73.7, 75.1], macro CER 40.5 [39.8, 41.3], micro CER 42.2 [41.5, 42.9].

Run: `pip install jiwer numpy pandas scipy` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py` (uses `../stats_utils.py`, `../paper_values.py`, `../results/`, and the predictions in `01_stage_wise_performance` / `02_normalization_and_decoding_choices`).
