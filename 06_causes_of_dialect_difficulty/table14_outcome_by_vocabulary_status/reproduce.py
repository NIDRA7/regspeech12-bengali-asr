"""Check Table 14 (outcome of each reference word, by vocabulary status: in the training vocabulary or out-of-vocabulary, OOV).
The per-class percentages come from the notebook output (results/table14_outcomes.csv; they need the training vocabulary of 65,297 words and the greedy predictions,
which are not in this repository; the code is ../code/analyses.py). What is checked here:
  1. the stored values equal the values printed in the paper, and each row adds up to 100%;
  2. the total number of reference words (71,868 + 6,892 = 78,760) equals the number recomputed from the saved final-system predictions;
  3. the pooled deletion rate implied by the final-system rows (20.9%) equals the deletion rate recomputed from the saved predictions.
Usage: python reproduce.py"""
import sys, os, glob, json, pickle
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); TOP = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(TOP, ".."))
sys.path.insert(0, os.path.join(REPO, "common"))
from scoring import score_by_dialect, bn
P5 = os.path.join(REPO, "01_stage_wise_performance", "stage5_global_5gram_final", "predictions")
A = json.load(open(os.path.join(TOP, "results", "analyses_results.json")))
def final_preds():
    refs, preds, dia = [], [], []
    for f in sorted(glob.glob(os.path.join(P5, "global5_*.pkl"))):
        o = pickle.load(open(f, "rb")); d = os.path.basename(f)[:-4].split("_", 1)[1]
        refs += [str(r) for r in o["refs"]]; preds += o["preds"]; dia += [d] * len(o["preds"])
    return refs, preds, dia
import jiwer
PAPER = {("Greedy", "In vocabulary"): (71868, 27.6, 59.1, 13.3), ("Greedy", "OOV"): (6892, 7.3, 78.8, 13.9),
         ("Final (5-gram)", "In vocabulary"): (71868, 33.3, 46.2, 20.5), ("Final (5-gram)", "OOV"): (6892, 1.2, 73.2, 25.6)}
df = pd.read_csv(os.path.join(HERE, "results", "table14_outcomes.csv")); ok = True
print(df.to_string(index=False))
for _, r in df.iterrows():
    e = PAPER[(r.system, r.word_type)]; got = (int(r.words), r.correct_pct, r.substituted_pct, r.deleted_pct)
    good = got == e and abs(r.correct_pct + r.substituted_pct + r.deleted_pct - 100) <= 0.2; ok &= good
    print(f"  {r.system:<15}{r.word_type:<14} stored = paper and rows add to 100%: {'PASS' if good else 'FAIL'}")
refs, preds, dia = final_preds()
m = jiwer.process_words([bn(r) for r in refs], [bn(p) if isinstance(p, str) else " " for p in preds]); n = m.hits + m.substitutions + m.deletions
fin = df[df.system == "Final (5-gram)"]; tot = int(fin.words.sum()); implied = (fin.words * fin.deleted_pct).sum() / tot
good = (n == tot == 78760); ok &= good; print(f"Reference words recomputed from predictions: {n}  (Table 14: {tot})  {'PASS' if good else 'FAIL'}")
rec = 100 * m.deletions / n; good = abs(rec - implied) <= 0.1; ok &= good
print(f"Pooled deletion rate of the final system: recomputed {rec:.1f}%, implied by Table 14 {implied:.1f}%  {'PASS' if good else 'FAIL'}")
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
