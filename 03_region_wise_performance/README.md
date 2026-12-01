# 4.3 Region-wise performance (paper Table 6, Figure 5)

Per-dialect WER and CER for the zero-shot model and the final system.

- [`zero_shot_raw/`](zero_shot_raw): zero-shot model, raw scoring
- [`zero_shot_bnunicode/`](zero_shot_bnunicode): zero-shot model, BnUnicode scoring
- [`final_bnunicode/`](final_bnunicode): final system (global 5-gram), BnUnicode scoring

Differences between systems are taken between the two BnUnicode columns. Each folder uses the predictions in `../01_stage_wise_performance/` and the shared scoring code in `../common/scoring.py`.
