# 4.6 Causes of dialect difficulty (paper Tables 13-15)

Three possible reasons for the high deletion rates of the hard dialects were checked: the out-of-vocabulary (OOV) rate, the audio duration, and the language model.

**What `reproduce.py` checks**
- Table 13 (OOV rate, mean duration, deletions with greedy decoding and with the final system, change, WER, per dialect): the stored values match the paper, and the final deletion rate is recomputed from the saved predictions.
- Table 15, first column (Spearman correlations across the 12 dialects): recomputed from the stored values.

**What is stored but not recomputed here**
- OOV rates, durations and greedy deletion rates need the training transcripts, the audio durations and the greedy predictions. The audio and the 300 MB logits are not in this repository.
- Table 14 (outcome of each reference word by vocabulary status) and the utterance-level and within-dialect columns of Table 15 are in `results/analyses_notebook_printout.txt` (printed by the notebook; the notebook calls them Tables 6 and 7). The code that produced them is `code/analyses.py`.

Table 14 (from the printout): for in-vocabulary words (71,868) correct words rise from 27.6% to 33.3% with the language model, substituted words fall from 59.1% to 46.2%, deleted words rise from 13.3% to 20.5%. For OOV words (6,892) correct words fall from 7.3% to 1.2% and deleted words rise from 13.9% to 25.6%.

Run: `pip install jiwer numpy pandas scipy matplotlib` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py` (needs the repo folders `common` and `01_stage_wise_performance`).
