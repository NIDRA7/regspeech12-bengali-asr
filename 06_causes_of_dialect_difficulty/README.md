# 4.6 Causes of dialect difficulty (paper Tables 13-15)

Three possible reasons for the high deletion rates of the hard dialects were checked: the out-of-vocabulary (OOV) rate, the audio duration, and the language model.

| Folder | Paper table | Content |
|---|---|---|
| `table13_possible_causes/` | Table 13 | OOV rate, duration, deletions (greedy and final), change and WER per dialect |
| `table14_outcome_by_vocabulary_status/` | Table 14 | correct / substituted / deleted words, in-vocabulary vs OOV, with and without the language model |
| `table15_spearman_correlations/` | Table 15 | Spearman correlations between the possible causes and recognition errors |

Each folder has its own README with the table, a `results/` file and a `reproduce.py`. In `results/` of this folder: `analyses_results.json` (stored per-dialect values) and `analyses_notebook_printout.txt` (everything the notebook printed; its table numbers differ from the paper's). `code/analyses.py` is the original notebook script that produces all of them.

Some values (OOV rates, durations, greedy deletion rates, the vocabulary split of Table 14, the utterance-level columns of Table 15) need the training transcripts, the audio and the greedy predictions. These are not in the repository, so those parts are stored values, checked against the paper and, where possible, against totals recomputed from the saved predictions (see each README).
