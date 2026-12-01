# Final system (global 5-gram), BnUnicode scoring

Paper: Section 4.3, Table 6 and Figure 5.

| Dialect | WER (%) | CER (%) |
|---|---|---|
| Comilla | 42.8 | 16.0 |
| Tangail | 45.0 | 17.0 |
| Habiganj | 64.1 | 30.2 |
| Narail | 69.7 | 37.3 |
| Narsingdi | 70.1 | 37.1 |
| Barishal | 74.7 | 43.7 |
| Sylhet | 75.6 | 42.8 |
| Rangpur | 79.7 | 47.2 |
| Noakhali | 80.6 | 52.8 |
| Sandwip | 84.9 | 53.3 |
| Kishoreganj | 86.8 | 58.0 |
| Chittagong | 87.5 | 51.3 |
| **Mean**| **71.8**| **40.5**|
| Standard deviation | 14.2 | 13.2 |

Mean is the unweighted mean over the 12 dialects. SD is the population standard deviation across dialects.

- `reproduce.py`: recomputes these numbers from the saved predictions in `01_stage_wise_performance`, checks them against the paper, writes `results/per_dialect_scores.csv` and draws `results/region_wise_figure.png`.
- `results/expected_table6_values.json`: the paper values used for the check.

Run: `pip install jiwer numpy pandas matplotlib` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py`.
