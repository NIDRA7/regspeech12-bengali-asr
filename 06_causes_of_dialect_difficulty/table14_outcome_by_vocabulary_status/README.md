# Table 14: outcome of each reference word, by vocabulary status

OOV = the word does not occur in the training transcripts (training vocabulary: 65,297 words).

| System | Word type | Words | Correct (%) | Substituted (%) | Deleted (%) |
|---|---|---|---|---|---|
| Greedy | In vocabulary | 71,868 | 27.6 | 59.1 | 13.3 |
| Greedy | OOV | 6,892 | 7.3 | 78.8 | 13.9 |
| Final (5-gram) | In vocabulary | 71,868 | 33.3 | 46.2 | 20.5 |
| Final (5-gram) | OOV | 6,892 | 1.2 | 73.2 | 25.6 |

The language model helps in-vocabulary words (correct 27.6% to 33.3%) but almost never recovers OOV words (7.3% to 1.2% correct), and it deletes more words (13.3% to 20.5%, and 13.9% to 25.6% for OOV words).

`results/table14_outcomes.csv` holds the values printed by the notebook. `reproduce.py` checks them against the paper, checks that the total word count (78,760) equals the count recomputed from the saved predictions, and checks that the pooled deletion rate implied by the final-system rows (20.9%) equals the one recomputed from the predictions. The class split itself needs the training vocabulary and the greedy predictions (not in this repository); the code is `../code/analyses.py`.

Run: `pip install jiwer numpy pandas scipy` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py` (needs the repo folders `common` and `01_stage_wise_performance`).
