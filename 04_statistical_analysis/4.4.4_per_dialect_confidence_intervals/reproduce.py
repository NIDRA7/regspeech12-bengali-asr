"""Reproduce Table 9: per-dialect WER and CER of the final system with 95% bootstrap CIs.
Usage: python reproduce.py"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from stats_utils import *
from paper_values import *

cnt = {"g5": counts(preds("global5"), "bnunicode")}
bs = bootstrap(cnt); p = point(cnt["g5"]); ds = sorted(cnt["g5"]); ok = True
print(f"{'Dialect':<13}{'N':<5}{'WER [CI]':<24}{'CER [CI]'}")
for i, d in enumerate(ds):
    e = T9[d]; lw = ci(bs["g5"]["wer_d"][i]); lc = ci(bs["g5"]["cer_d"][i])
    good = (close(p["wer_d"][d], e[0], 0.1) and close(p["cer_d"][d], e[2], 0.1) and close(lw[0], e[1][0], 0.3) and close(lw[1], e[1][1], 0.3)
            and close(lc[0], e[3][0], 0.3) and close(lc[1], e[3][1], 0.3)); ok &= good
    print(f"{d:<13}{len(cnt['g5'][d]):<5}{p['wer_d'][d]:.1f} [{lw[0]:.1f},{lw[1]:.1f}]    {p['cer_d'][d]:.1f} [{lc[0]:.1f},{lc[1]:.1f}]  {'OK' if good else 'XX'}")
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
