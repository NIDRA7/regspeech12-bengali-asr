# 4.4.6 Variability across training seeds (Table 11)

WER and CER over three fine-tuning runs (seeds 42, 43, 44). Decoding settings were tuned once on seed 42 and reused for the other seeds. SD is the sample standard deviation (ddof=1).
`predictions/` holds the final-system (global 5-gram) predictions of seeds 43 and 44. The seed-42 predictions are in `01_stage_wise_performance/stage5_global_5gram_final/`.

Run: `pip install jiwer numpy pandas scipy` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py` (uses `../stats_utils.py`, `../paper_values.py`, `../results/`, and the predictions in `01_stage_wise_performance` / `02_normalization_and_decoding_choices`).
