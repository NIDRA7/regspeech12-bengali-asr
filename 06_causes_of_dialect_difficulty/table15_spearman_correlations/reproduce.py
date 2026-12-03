"""Check Table 15 (Spearman correlations between the possible causes and recognition errors).
  - Column "across 12 dialects": recomputed here from the stored per-dialect values (../results/analyses_results.json).
  - Columns "across 2,132 utterances" and "mean within-dialect rho": stored notebook output (results/table15_spearman.csv). They need per-utterance
    OOV rates, durations and greedy predictions (not in this repository); the code is ../code/analyses.py. Here they are checked against the paper.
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
from scipy.stats import spearmanr
ds = sorted(A["causes"]); g = lambda k: [A["causes"][d][k] for d in ds]
oov, dur, dfi, chg = g("oov"), g("dur"), g("df"), g("chg"); wer = [A["wer_per_dialect"][d] for d in ds]
PAIRS = {"OOV rate vs WER": (oov, wer), "OOV rate vs deletion rate": (oov, dfi), "Duration vs WER": (dur, wer),
         "Duration vs deletion rate": (dur, dfi), "OOV rate vs change in deletions": (oov, chg)}
# paper Table 15: (rho 12 dialects, p, rho utterances, p text, within-dialect rho)
PAPER = {"OOV rate vs WER": (0.32, 0.308, 0.15, "<0.001", 0.25), "OOV rate vs deletion rate": (0.38, 0.217, 0.15, "<0.001", -0.02),
         "Duration vs WER": (-0.04, 0.897, 0.04, 0.073, 0.02), "Duration vs deletion rate": (0.01, 0.966, -0.03, 0.243, 0.03),
         "OOV rate vs change in deletions": (0.35, 0.265, 0.17, "<0.001", 0.09)}
S = pd.read_csv(os.path.join(HERE, "results", "table15_spearman.csv")).set_index("relationship"); ok = True
print(f"{'Relationship':<34}{'12 dialects':<22}{'2,132 utterances (stored)':<28}{'within-dialect (stored)'}")
for k, (x, y) in PAIRS.items():
    r, p = spearmanr(x, y); e = PAPER[k]; s = S.loc[k]
    ptxt = (s.p_2132_utterances < 0.001) if e[3] == "<0.001" else abs(s.p_2132_utterances - e[3]) <= 0.001
    good = (abs(r - e[0]) <= 0.011 and abs(p - e[1]) <= 0.011 and abs(s.rho_2132_utterances - e[2]) <= 0.011 and ptxt and abs(s.mean_within_dialect_rho - e[4]) <= 0.011); ok &= good
    print(f"{k:<34}{r:+.2f} (p = {p:.3f})      {s.rho_2132_utterances:+.2f} (p = {s.p_2132_utterances:.3g})         {s.mean_within_dialect_rho:+.2f}      {'PASS' if good else 'FAIL'}")
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
