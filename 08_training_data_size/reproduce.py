"""Reproduce Table 17 and Figure 8: training-set size vs WER of the final system (BnUnicode scoring), with Pearson and Spearman correlations.
Training-set sizes are the stored counts in results/analyses_results.json (they sum to the 17,049 training utterances); WER is recomputed from the saved predictions.
Usage: python reproduce.py"""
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
from scipy.stats import pearsonr, spearmanr
T17 = {"comilla": (254, 42.8), "tangail": (1017, 45.0), "habiganj": (936, 64.1), "narail": (1487, 69.7), "narsingdi": (1099, 70.1), "barishal": (804, 74.7),
       "sylhet": (6100, 75.6), "rangpur": (1038, 79.7), "noakhali": (222, 80.6), "sandwip": (1048, 84.9), "kishoreganj": (1639, 86.8), "chittagong": (1405, 87.5)}
refs, preds, dia = final_preds(); r5 = score_by_dialect(refs, preds, dia, "bnunicode"); ok = True; rows = []
for d, (n, w) in T17.items():
    good = A["train_size"][d] == n and abs(r5["wer_per_dialect"][d] - w) <= 0.1; ok &= good
    rows.append({"dialect": d, "training_utterances": A["train_size"][d], "WER": round(r5["wer_per_dialect"][d], 1), "match": "PASS" if good else "FAIL"})
df = pd.DataFrame(rows).sort_values("WER"); print(df.to_string(index=False))
tot = sum(A["train_size"].values()); good = tot == 17049; ok &= good; print(f"Sum of training utterances: {tot} (paper: 17,049)  {'PASS' if good else 'FAIL'}")
x = [T17[d][0] for d in T17]; y = [r5["wer_per_dialect"][d] for d in T17]
pr, pp = pearsonr(x, y); sr, sp = spearmanr(x, y)
good = abs(pr - 0.197) <= 0.002 and abs(pp - 0.54) <= 0.01 and abs(sr - 0.385) <= 0.002 and abs(sp - 0.22) <= 0.01; ok &= good
print(f"Pearson r = {pr:.3f} (p = {pp:.2f})   Spearman rho = {sr:.3f} (p = {sp:.2f})   paper: r = 0.197 (p = 0.54), rho = 0.385 (p = 0.22)   {'PASS' if good else 'FAIL'}")
df.to_csv(os.path.join(HERE, "results", "table17_training_size_vs_wer.csv"), index=False)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 4.5)); ax.scatter(x, y, color="#6666CC", s=60)
ax.set_xlabel("Training utterances"); ax.set_ylabel("WER (%)"); ax.set_ylim(30, 100); ax.set_title("Training-set size and WER across dialects"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "figure8_training_size_vs_wer.png"), dpi=200)
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
