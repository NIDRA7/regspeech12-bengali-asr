"""Reproduce Table 7: macro and micro WER/CER with 95% bootstrap CIs (10,000 resamples of test utterances within each dialect).
Greedy predictions are not stored (they need the 300 MB logits file), so the greedy row is checked from the stored point estimates only.
Usage: python reproduce.py"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from stats_utils import *
from paper_values import *

names = ["zero_shot", "global4_b200", "dialect4_tuned", "global5"]
cnt = {n: counts(preds(n), "bnunicode") for n in names}
bs = bootstrap(cnt)
ok = True
print(f"{'System':<16}{'macro WER [CI]':<26}{'micro WER [CI]':<26}{'macro CER [CI]':<26}{'micro CER [CI]'}")
for n in names:
    p = point(cnt[n]); e = T7[n]; row = []
    for k, (v, c) in zip(("macro_wer", "micro_wer", "macro_cer", "micro_cer"), ((e[0], e[1]), (e[2], e[3]), (e[4], e[5]), (e[6], e[7]))):
        lo, hi = ci(bs[n][k]); good = close(p[k], v, 0.1) and close(lo, c[0], 0.2) and close(hi, c[1], 0.2); ok &= good
        row.append(f"{p[k]:.1f} [{lo:.1f},{hi:.1f}] {'OK' if good else 'XX'}")
    print(f"{n:<16}" + "".join(f"{r:<26}" for r in row))
g = STATS["Fine-tuned, greedy"]; e = T7["greedy"]
good = all(close(g[k], v, 0.1) for k, v in (("macro_wer", e[0]), ("micro_wer", e[2]), ("macro_cer", e[4]), ("micro_cer", e[6]))); ok &= good
print(f"greedy (stored)  {g['macro_wer']:.1f} / {g['micro_wer']:.1f} / {g['macro_cer']:.1f} / {g['micro_cer']:.1f}  {'OK' if good else 'XX'}  (CIs: see paper)")
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
