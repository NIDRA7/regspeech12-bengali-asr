# Zero-shot model, BnUnicode scoring

Paper: Section 4.3, Table 6 and Figure 5.

| Dialect | WER (%) | CER (%) |
|---|---|---|
| Comilla | 58.1 | 26.3 |
| Tangail | 58.4 | 26.0 |
| Habiganj | 85.8 | 49.6 |
| Narail | 86.6 | 57.7 |
| Narsingdi | 89.5 | 59.0 |
| Barishal | 90.2 | 62.3 |
| Sylhet | 91.0 | 61.4 |
| Rangpur | 93.3 | 68.5 |
| Noakhali | 97.9 | 76.6 |
| Sandwip | 97.2 | 76.6 |
| Kishoreganj | 95.1 | 74.9 |
| Chittagong | 96.7 | 66.1 |
| **Mean**| **86.6**| **58.7**|
| Standard deviation | 13.3 | 16.5 |

Mean is the unweighted mean over the 12 dialects. SD is the population standard deviation across dialects.

- `reproduce.py`: recomputes these numbers from the saved predictions in `01_stage_wise_performance`, checks them against the paper, writes `results/per_dialect_scores.csv` and draws `results/region_wise_figure.png`.
- `results/expected_table6_values.json`: the paper values used for the check.

Run: `pip install jiwer numpy pandas matplotlib` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py`.
