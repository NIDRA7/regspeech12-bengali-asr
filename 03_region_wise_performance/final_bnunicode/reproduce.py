"""Reproduce the "Final system (global 5-gram), BnUnicode scoring" columns of Table 6 (per-dialect WER and CER, mean, SD) and draw the region-wise figure.
Usage: python reproduce.py   (needs folders 01_stage_wise_performance and common in the repo)"""
import sys, os, glob, json, pickle
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "common"))
from scoring import score_by_dialect
refs, preds, dia = [], [], []
for f in sorted(glob.glob(os.path.join(REPO, "01_stage_wise_performance", "stage5_global_5gram_final", "predictions", "global5_*.pkl"))):
    o = pickle.load(open(f, "rb")); dn = os.path.basename(f)[:-4].split("_", 1)[1]
    refs += [str(r) for r in o["refs"]]; preds += o["preds"]; dia += [dn] * len(o["preds"])
r = score_by_dialect(refs, preds, dia, "bnunicode")
E = json.load(open(os.path.join(HERE, "results", "expected_table6_values.json")))
ok = True; rows = []
for d, (w, c) in E["dialect_wer_cer"].items():
    gw, gc = r["wer_per_dialect"][d.lower()] if d.lower() in r["wer_per_dialect"] else r["wer_per_dialect"][d], r["cer_per_dialect"][d.lower()] if d.lower() in r["cer_per_dialect"] else r["cer_per_dialect"][d]
    good = abs(gw - w) <= 0.1 and abs(gc - c) <= 0.1; ok &= good
    rows.append({"dialect": d, "WER": round(gw, 1), "CER": round(gc, 1), "paper_WER": w, "paper_CER": c, "match": "PASS" if good else "FAIL"})
wv = np.array(list(r["wer_per_dialect"].values())); cv = np.array(list(r["cer_per_dialect"].values()))
summary = {"mean_WER": wv.mean(), "mean_CER": cv.mean(), "SD_WER": wv.std(ddof=0), "SD_CER": cv.std(ddof=0)}
exp = E["mean"] + E["sd_population"]
got = [summary["mean_WER"], summary["mean_CER"], summary["SD_WER"], summary["SD_CER"]]
good = all(abs(g - e) <= 0.1 for g, e in zip(got, exp)); ok &= good
print(pd.DataFrame(rows).to_string(index=False))
print("Mean/SD  got:", [round(x, 1) for x in got], " paper:", exp, " PASS" if good else " FAIL")
pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "per_dialect_scores.csv"), index=False)
# figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
order = sorted(E["dialect_wer_cer"], key=lambda d: E["dialect_wer_cer"][d][0]) if "zero_shot" in "final_bnunicode" else sorted(E["dialect_wer_cer"], key=lambda d: E["dialect_wer_cer"][d][0])
x = np.arange(len(order)); fig, ax = plt.subplots(figsize=(11.5, 5))
ax.bar(x - 0.2, [r["wer_per_dialect"][d] if d in r["wer_per_dialect"] else r["wer_per_dialect"][d.lower()] for d in order], 0.4, label="WER", color="#4F81BD")
ax.bar(x + 0.2, [r["cer_per_dialect"][d] if d in r["cer_per_dialect"] else r["cer_per_dialect"][d.lower()] for d in order], 0.4, label="CER", color="#C0504D")
ax.set_xticks(x); ax.set_xticklabels(order, rotation=45, ha="right"); ax.set_ylabel("Error rate (%)"); ax.set_ylim(0, 120)
ax.set_title("Region-wise WER and CER: Final system (global 5-gram), BnUnicode scoring"); ax.legend(loc="upper left")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "results", "region_wise_figure.png"), dpi=200)
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
