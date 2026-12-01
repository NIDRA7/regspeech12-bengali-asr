"""Reproduce Table 8: paired change in WER for each component, with 95% bootstrap CIs and Wilcoxon p.
Rows that involve the greedy system use the stored per-dialect values (greedy predictions are not stored), so their CIs are not recomputed.
Usage: python reproduce.py"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from stats_utils import *
from paper_values import *

from scipy.stats import wilcoxon
sysn = {"zs": ("zero_shot", "bnunicode"), "g4_200": ("global4_b200", "bnunicode"), "d4_200": ("dialect4_b200", "bnunicode"),
        "g5_bn": ("global5", "bnunicode"), "g4_100": ("global4_b100", "bnunicode"), "g5_raw": ("global5", "raw"), "g5_std": ("global5", "standard")}
cnt = {k: counts(preds(n), norm) for k, (n, norm) in sysn.items()}
bs = bootstrap(cnt); pt = {k: point(v) for k, v in cnt.items()}
pairs = {"Dialect-aware LM (vs. global)": ("g4_200", "d4_200"), "n-gram order (4-gram -> 5-gram)": ("g4_200", "g5_bn"),
         "Overall (zero-shot -> final)": ("zs", "g5_bn"), "Beam width (100 -> 200)": ("g4_100", "g4_200"),
         "Normalization (raw -> standard)": ("g5_raw", "g5_std"), "Normalization (standard -> BnUnicode)": ("g5_std", "g5_bn")}
ok = True
print(f"{'Component':<40}{'macro change [CI]':<24}{'micro change [CI]':<24}{'Wilcoxon p'}")
def wp(a, b):
    ds = sorted(a); return wilcoxon([a[d] for d in ds], [b[d] for d in ds]).pvalue
for comp, (a, b) in pairs.items():
    e = T8[comp]; dm = pt[b]["macro_wer"] - pt[a]["macro_wer"]; di = pt[b]["micro_wer"] - pt[a]["micro_wer"]
    cm = ci(bs[b]["macro_wer"] - bs[a]["macro_wer"]); ci_ = ci(bs[b]["micro_wer"] - bs[a]["micro_wer"]); p = wp(pt[a]["wer_d"], pt[b]["wer_d"])
    good = (close(dm, e[0], 0.1) and close(di, e[2], 0.1) and close(cm[0], e[1][0], 0.2) and close(cm[1], e[1][1], 0.2)
            and close(ci_[0], e[3][0], 0.2) and close(ci_[1], e[3][1], 0.2) and (abs(p - e[4]) <= 0.002 if e[4] < 0.01 else abs(p - e[4]) <= 0.01)); ok &= good
    print(f"{comp:<40}{dm:+.1f} [{cm[0]:+.1f},{cm[1]:+.1f}]   {di:+.1f} [{ci_[0]:+.1f},{ci_[1]:+.1f}]   {p:.3g}  {'OK' if good else 'XX'}")
# rows with the greedy system: from stored per-dialect WER values
G, Z, F = STATS["Fine-tuned, greedy"], STATS["Zero-shot"], STATS["Global 4-gram, beam 200"]
for comp, (a, b) in {"Fine-tuning (zero-shot -> greedy)": (Z, G), "LM decoding (greedy -> 4-gram)": (G, F)}.items():
    e = T8[comp]; dm = b["macro_wer"] - a["macro_wer"]; di = b["micro_wer"] - a["micro_wer"]; p = wp(a["wd"], b["wd"])
    good = close(dm, e[0], 0.1) and close(di, e[2], 0.1) and abs(p - e[4]) <= 0.002; ok &= good
    print(f"{comp:<40}{dm:+.1f} (stored)        {di:+.1f} (stored)        {p:.3g}  {'OK' if good else 'XX'}   CI: see paper")
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
