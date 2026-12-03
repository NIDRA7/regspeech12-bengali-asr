# 4.7 Character-level error analysis (paper Table 16, Figure 7)

Production ratio = number of characters of a category in the system output / number in the reference (final system, BnUnicode scoring). A ratio below 1 means the category is under-produced.

| Character category | In reference | In output | Production ratio |
|---|---|---|---|
| Vowel signs | 105,557 | 93,108 | 0.882 |
| Simple consonants | 164,241 | 142,100 | 0.865 |
| Nukta-bearing characters | 9,428 | 6,721 | 0.713 |
| Conjunct consonants | 10,264 | 6,447 | 0.628 |
| Independent vowels | 37,462 | 23,050 | 0.615 |

- Conjunct consonants are counted by their hasanta (virama) character.
- `reproduce.py` recounts the characters in the normalized references and outputs, checks the counts and ratios against the paper, writes `results/table16_character_ratios.csv` and draws `results/figure7_character_ratios.png`.
- `code/analyses.py` is the original notebook script.

Run: `pip install jiwer numpy pandas scipy matplotlib` and `pip install --no-deps bnunicodenormalizer`, then `python reproduce.py` (needs the repo folders `common` and `01_stage_wise_performance`).
