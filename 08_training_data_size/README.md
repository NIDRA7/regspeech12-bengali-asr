# 4.8 Training data quantity and regional performance (paper Table 17, Figure 8)

Training utterances per dialect against WER of the final system (BnUnicode scoring).

| Dialect | Training utterances | WER (%) |
|---|---|---|
| Comilla | 254 | 42.8 |
| Tangail | 1,017 | 45.0 |
| Habiganj | 936 | 64.1 |
| Narail | 1,487 | 69.7 |
| Narsingdi | 1,099 | 70.1 |
| Barishal | 804 | 74.7 |
| Sylhet | 6,100 | 75.6 |
| Rangpur | 1,038 | 79.7 |
| Noakhali | 222 | 80.6 |
| Sandwip | 1,048 | 84.9 |
| Kishoreganj | 1,639 | 86.8 |
| Chittagong | 1,405 | 87.5 |

Pearson r = 0.197 (p = 0.54); Spearman rho = 0.385 (p = 0.22). Neither is significant, so the amount of training data alone does not explain the differences between dialects.

- Training-set sizes are the stored counts in `results/analyses_results.json` (they sum to 17,049). WER is recomputed from the saved predictions.
- `reproduce.py` checks the table and the correlations, writes `results/table17_training_size_vs_wer.csv` and draws `results/figure8_training_size_vs_wer.png`.

Run: `pip install jiwer numpy pandas scipy matplotlib` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py` (needs the repo folders `common` and `01_stage_wise_performance`).
