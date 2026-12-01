# 4.4 Statistical analysis (paper Tables 7-11)

| Folder | Paper table | What it checks |
|---|---|---|
| `4.4.2_macro_micro_averages/` | Table 7 | macro and micro WER/CER with 95% bootstrap CIs |
| `4.4.3_tests_for_each_component/` | Table 8 | paired change in WER per component, CIs, Wilcoxon p |
| `4.4.4_per_dialect_confidence_intervals/` | Table 9 | per-dialect WER and CER of the final system with CIs |
| `4.4.5_dialect_level_tests/` | Table 10 | paired t-test, Wilcoxon test and bootstrap CI over the 12 dialects |
| `4.4.6_seed_variability/` | Table 11 | WER and CER over seeds 42, 43, 44 |

Shared files in this folder:
- `stats_utils.py`: loads the saved predictions, counts errors per utterance, runs the paired bootstrap (10,000 resamples of test utterances within each dialect, seed 42).
- `paper_values.py`: the numbers printed in the paper, used for the PASS/FAIL checks.
- `results/stats_point_estimates.json`: stored macro/micro WER and CER and per-dialect values of every system.
- `results/seed_table.json`: stored seed results.
- `code/`: the original notebook scripts (`compute_stats.py`, `dialect_level_tests.py`, `score_seeds.py`).

Greedy predictions are not stored (they come from a 300 MB logits file). Everything involving the greedy system is therefore checked from the stored per-dialect values in `results/`, and the CIs of those rows are taken from the paper. All other rows are recomputed from the saved predictions. The Table 7, 8 and 9 scripts re-run the bootstrap, so they can take 1-2 minutes.
