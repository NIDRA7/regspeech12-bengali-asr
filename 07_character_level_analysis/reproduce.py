"""Reproduce Table 16 (character-category production ratios of the final system, BnUnicode scoring) and Figure 7.
Characters are counted in the normalized reference and output text of the final system. Usage: python reproduce.py"""
import sys, os, glob, json, pickle
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "common"))
from scoring import score_by_dialect, bn
P5 = os.path.join(REPO, "01_stage_wise_performance", "stage5_global_5gram_final", "predictions")
A = json.load(open(os.path.join(HERE, "results", "analyses_results.json")))
def final_preds():
    refs, preds, dia = [], [], []
    for f in sorted(glob.glob(os.path.join(P5, "global5_*.pkl"))):
        o = pickle.load(open(f, "rb")); d = os.path.basename(f)[:-4].split("_", 1)[1]
        refs += [str(r) for r in o["refs"]]; preds += o["preds"]; dia += [d] * len(o["preds"])
    return refs, preds, dia
VOWEL_SIGNS = set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc")
INDEP = set("\u0985\u0986\u0987\u0988\u0989\u098a\u098b\u098f\u0990\u0993\u0994")
NUKTA_PRECOMPOSED = set("\u09dc\u09dd\u09df")      # BnUnicodeNormalizer merges letter + nukta
def char_classes(text):
    c = {"Vowel signs": 0, "Simple consonants": 0, "Nukta-bearing characters": 0, "Conjunct consonants": 0, "Independent vowels": 0}
    for ch in text:
        if ch in VOWEL_SIGNS: c["Vowel signs"] += 1
        elif ch == "\u09bc" or ch in NUKTA_PRECOMPOSED: c["Nukta-bearing characters"] += 1
        elif ch == "\u09cd": c["Conjunct consonants"] += 1          # a conjunct is counted by its hasanta (virama)
        elif ch in INDEP: c["Independent vowels"] += 1
        elif "\u0995" <= ch <= "\u09b9": c["Simple consonants"] += 1
    return c
T16 = {"Vowel signs": (105557, 93108, 0.882), "Simple consonants": (164241, 142100, 0.865), "Nukta-bearing characters": (9428, 6721, 0.713),
       "Conjunct consonants": (10264, 6447, 0.628), "Independent vowels": (37462, 23050, 0.615)}
refs, preds, dia = final_preds()
rc = char_classes(" ".join(bn(r) for r in refs)); pc = char_classes(" ".join(bn(p) if isinstance(p, str) else " " for p in preds))
ok = True; rows = []
print(f"{'Character category':<26}{'In reference':<14}{'In output':<12}{'Ratio':<8}paper ratio")
for k, (er, eo, ratio) in T16.items():
    r = pc[k] / rc[k]; good = rc[k] == er and pc[k] == eo and abs(r - ratio) <= 0.0006; ok &= good
    print(f"{k:<26}{rc[k]:<14}{pc[k]:<12}{r:<8.3f}{ratio}   {'PASS' if good else 'FAIL'}")
    rows.append({"category": k, "in_reference": rc[k], "in_output": pc[k], "production_ratio": round(r, 3), "match": "PASS" if good else "FAIL"})
pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "table16_character_ratios.csv"), index=False)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 4)); ks = list(T16)[::-1]
ax.barh(ks, [pc[k] / rc[k] for k in ks], color="#9BBB59")
for i, k in enumerate(ks): ax.text(pc[k] / rc[k] + 0.01, i, f"{pc[k] / rc[k]:.3f}", va="center")
ax.set_xlim(0, 1.0); ax.set_xlabel("Production ratio"); ax.set_title("Bengali character-category reproduction ratios"); plt.tight_layout()
plt.savefig(os.path.join(HERE, "results", "figure7_character_ratios.png"), dpi=200)
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
