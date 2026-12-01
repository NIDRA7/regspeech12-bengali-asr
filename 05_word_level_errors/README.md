# 4.5 Word-level error analysis (paper Table 12, Figure 6)

Substitutions, deletions and insertions of the final system (global 5-gram, BnUnicode scoring) as percentages of the reference words, per dialect.
Pooled over all dialects: substitutions 65.3%, deletions 28.1%, insertions 6.6% of word errors.

- `reproduce.py`: recomputes Table 12 and the overall composition from the saved predictions in `01_stage_wise_performance`, checks them against the paper, writes `results/table12_word_level_errors.csv` and draws `results/figure6_word_level_errors.png`.
- `code/analyses_word_level_and_causes.py`: the original notebook script for the word-level, OOV, duration and character analyses (also used in `06`).

Run: `pip install jiwer numpy pandas matplotlib` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py`.
