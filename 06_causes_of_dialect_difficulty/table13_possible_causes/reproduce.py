"""Reproduce Table 13 (possible causes of difficulty per dialect: OOV rate, mean duration, deletions with greedy decoding and with the final system, change, WER).
The values stored in ../results/analyses_results.json are compared with the paper, and the final deletion rate is recomputed from the saved predictions.
The OOV rates, durations and greedy deletion rates themselves need the training transcripts, the audio and the greedy predictions (not in this repository);
the code that produced them is ../code/analyses.py. Usage: python reproduce.py"""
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
from scipy.stats import spearmanr
# paper Table 13: dialect: (OOV %, mean duration s, deletions greedy %, deletions final %, change, WER %)
T13 = {"comilla": (8.6, 16.6, 5.9, 7.1, 1.2, 42.8), "tangail": (9.7, 16.4, 8.0, 8.9, 0.9, 45.0), "habiganj": (7.9, 17.8, 8.8, 10.3, 1.5, 64.1),
       "narail": (8.6, 16.6, 13.7, 19.3, 5.5, 69.7), "narsingdi": (9.0, 16.5, 14.8, 22.5, 7.7, 70.1), "barishal": (10.6, 17.4, 18.4, 25.8, 7.4, 74.7),
       "sylhet": (5.6, 17.5, 10.0, 15.0, 5.0, 75.6), "rangpur": (12.2, 16.5, 16.4, 27.3, 11.0, 79.7), "noakhali": (8.1, 17.2, 19.0, 34.5, 15.5, 80.6),
       "sandwip": (7.9, 17.1, 21.7, 34.4, 12.7, 84.9), "kishoreganj": (15.7, 17.1, 19.4, 37.8, 18.3, 86.8), "chittagong": (11.4, 16.1, 15.8, 27.7, 11.9, 87.5)}
refs, preds, dia = final_preds(); ok = True; rows = []
for d, e in T13.items():
    c = A["causes"][d]; w = A["wer_per_dialect"][d]
    ix = [i for i, x in enumerate(dia) if x == d]
    m = jiwer.process_words([bn(refs[i]) for i in ix], [bn(preds[i]) if isinstance(preds[i], str) else " " for i in ix]); n = m.hits + m.substitutions + m.deletions
    del_final = 100 * m.deletions / n
    got = (c["oov"], c["dur"], c["dg"], c["df"], c["chg"], w)
    good = all(abs(a - b) <= 0.05 + 0.05 for a, b in zip(got, e)) and abs(del_final - e[3]) <= 0.1; ok &= good
    rows.append({"dialect": d, "OOV": round(c["oov"], 1), "duration_s": round(c["dur"], 1), "del_greedy": round(c["dg"], 1), "del_final": round(c["df"], 1),
                 "del_final_recomputed": round(del_final, 1), "change": round(c["chg"], 1), "WER": round(w, 1), "match": "PASS" if good else "FAIL"})
df = pd.DataFrame(rows); print(df.to_string(index=False))
df.to_csv(os.path.join(HERE, "results", "table13_causes.csv"), index=False)
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
