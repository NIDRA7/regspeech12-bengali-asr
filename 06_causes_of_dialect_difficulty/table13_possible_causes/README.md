# Table 13: possible causes of difficulty, per dialect

OOV rate, mean audio duration, deletion rate with greedy decoding and with the final system (global 5-gram), the change, and WER (BnUnicode scoring).

| Dialect | OOV (%) | Mean duration (s) | Deletions, greedy (%) | Deletions, final (%) | Change | WER (%) |
|---|---|---|---|---|---|---|
| Comilla | 8.6 | 16.6 | 5.9 | 7.1 | +1.2 | 42.8 |
| Tangail | 9.7 | 16.4 | 8.0 | 8.9 | +0.9 | 45.0 |
| Habiganj | 7.9 | 17.8 | 8.8 | 10.3 | +1.5 | 64.1 |
| Narail | 8.6 | 16.6 | 13.7 | 19.3 | +5.5 | 69.7 |
| Narsingdi | 9.0 | 16.5 | 14.8 | 22.5 | +7.7 | 70.1 |
| Barishal | 10.6 | 17.4 | 18.4 | 25.8 | +7.4 | 74.7 |
| Sylhet | 5.6 | 17.5 | 10.0 | 15.0 | +5.0 | 75.6 |
| Rangpur | 12.2 | 16.5 | 16.4 | 27.3 | +11.0 | 79.7 |
| Noakhali | 8.1 | 17.2 | 19.0 | 34.5 | +15.5 | 80.6 |
| Sandwip | 7.9 | 17.1 | 21.7 | 34.4 | +12.7 | 84.9 |
| Kishoreganj | 15.7 | 17.1 | 19.4 | 37.8 | +18.3 | 86.8 |
| Chittagong | 11.4 | 16.1 | 15.8 | 27.7 | +11.9 | 87.5 |

`reproduce.py` compares the stored values with the paper and recomputes the final deletion rate from the saved predictions. The OOV rates, durations and greedy deletion rates need the training transcripts, the audio and the greedy predictions (not in this repository); the code that produced them is `../code/analyses.py`.

Run: `pip install jiwer numpy pandas scipy` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py` (needs the repo folders `common` and `01_stage_wise_performance`).
