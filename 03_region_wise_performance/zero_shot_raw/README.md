# Zero-shot model, raw scoring

Paper: Section 4.3, Table 6 and Figure 5.

| Dialect | WER (%) | CER (%) |
|---|---|---|
| Comilla | 65.0 | 28.3 |
| Tangail | 64.4 | 27.7 |
| Habiganj | 89.3 | 51.7 |
| Narail | 88.8 | 59.0 |
| Narsingdi | 91.7 | 60.7 |
| Barishal | 91.7 | 63.4 |
| Sylhet | 92.5 | 62.7 |
| Rangpur | 95.1 | 70.0 |
| Noakhali | 98.0 | 77.8 |
| Sandwip | 97.7 | 77.2 |
| Kishoreganj | 96.3 | 75.9 |
| Chittagong | 97.7 | 67.4 |
| **Mean**| **89.0**| **60.1**|
| Standard deviation | 11.3 | 16.2 |

Mean is the unweighted mean over the 12 dialects. SD is the population standard deviation across dialects.

- `reproduce.py`: recomputes these numbers from the saved predictions in `01_stage_wise_performance`, checks them against the paper, writes `results/per_dialect_scores.csv` and draws `results/region_wise_figure.png`.
- `results/expected_table6_values.json`: the paper values used for the check.

Run: `pip install jiwer numpy pandas matplotlib` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py`.
