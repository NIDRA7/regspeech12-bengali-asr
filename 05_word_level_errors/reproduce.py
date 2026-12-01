"""Reproduce Table 12 (word-level errors of the final system: substitutions, deletions, insertions as % of reference words,
per dialect), the overall error composition (Section 4.5) and Figure 6 (stacked bars), BnUnicode scoring.
Usage: python reproduce.py   (needs folders 01_stage_wise_performance and common in the repo)"""
import sys, os, glob, json, pickle
import numpy as np, pandas as pd, jiwer
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "common"))
from scoring import bn
P = os.path.join(REPO, "01_stage_wise_performance", "stage5_global_5gram_final", "predictions")
# paper Table 12: dialect: (test utterances, Sub, Del, Ins, WER)
T12 = {"comilla": (32, 32.9, 7.1, 2.8, 42.8), "tangail": (127, 33.2, 8.9, 2.9, 45.0), "habiganj": (117, 46.9, 10.3, 7.0, 64.1),
       "narail": (186, 47.5, 19.3, 3.0, 69.7), "narsingdi": (137, 46.1, 22.5, 1.6, 70.1), "barishal": (101, 46.6, 25.8, 2.3, 74.7),
       "sylhet": (762, 51.0, 15.0, 9.6, 75.6), "rangpur": (130, 51.1, 27.3, 1.3, 79.7), "noakhali": (28, 44.7, 34.5, 1.4, 80.6),
       "sandwip": (131, 49.4, 34.4, 1.1, 84.9), "kishoreganj": (205, 47.5, 37.8, 1.6, 86.8), "chittagong": (176, 58.3, 27.7, 1.5, 87.5)}
ok = True; rows = []; S = D = I = N = 0
for d, (n_utt, es, ed, ei, ew) in T12.items():
    o = pickle.load(open(os.path.join(P, f"global5_{d}.pkl"), "rb"))
    refs = [bn(str(r)) for r in o["refs"]]; hyps = [bn(h) if isinstance(h, str) else " " for h in o["preds"]]
    m = jiwer.process_words(refs, hyps); n = m.hits + m.substitutions + m.deletions
    s_, d_, i_ = (100 * m.substitutions / n, 100 * m.deletions / n, 100 * m.insertions / n)
    S += m.substitutions; D += m.deletions; I += m.insertions; N += n
    good = (len(refs) == n_utt and abs(s_ - es) <= 0.1 and abs(d_ - ed) <= 0.1 and abs(i_ - ei) <= 0.1 and abs(s_ + d_ + i_ - ew) <= 0.15); ok &= good
    rows.append({"dialect": d, "test_utterances": len(refs), "Sub": round(s_, 1), "Del": round(d_, 1), "Ins": round(i_, 1), "WER": round(s_ + d_ + i_, 1), "match": "PASS" if good else "FAIL"})
df = pd.DataFrame(rows).sort_values("WER"); print(df.to_string(index=False))
tot = S + D + I; comp = (100 * S / tot, 100 * D / tot, 100 * I / tot); good = all(abs(a - b) <= 0.1 for a, b in zip(comp, (65.3, 28.1, 6.6))); ok &= good
print(f"Overall composition of word errors (pooled): Sub {comp[0]:.1f}%  Del {comp[1]:.1f}%  Ins {comp[2]:.1f}%   paper: 65.3 / 28.1 / 6.6   {'PASS' if good else 'FAIL'}")
df.to_csv(os.path.join(HERE, "results", "table12_word_level_errors.csv"), index=False)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(11, 5.5)); x = np.arange(len(df))
ax.bar(x, df.Sub, label="Substitutions", color="#F79646"); ax.bar(x, df.Del, bottom=df.Sub, label="Deletions", color="#4F81BD")
ax.bar(x, df.Ins, bottom=df.Sub + df.Del, label="Insertions", color="#808080")
ax.set_xticks(x); ax.set_xticklabels([d.capitalize() for d in df.dialect], rotation=45, ha="right"); ax.set_ylabel("WER component (%)"); ax.set_ylim(0, 100)
ax.set_title("Per-dialect word-level error composition"); ax.legend(loc="upper left"); plt.tight_layout()
plt.savefig(os.path.join(HERE, "results", "figure6_word_level_errors.png"), dpi=200)
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
