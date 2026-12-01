"""Reproduce Table 10: paired t-test, Wilcoxon test and bootstrap CI over the 12 per-dialect WER values (each dialect is one observation).
Uses the stored per-dialect WERs (results/stats_point_estimates.json). Usage: python reproduce.py"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from stats_utils import *
from paper_values import *

from scipy.stats import wilcoxon, ttest_rel
W = {k: np.array([v["wd"][d] for d in sorted(v["wd"])]) for k, v in STATS.items()}
pairs = {"Fine-tuning": ("Zero-shot", "Fine-tuned, greedy"), "LM decoding": ("Fine-tuned, greedy", "Global 4-gram, beam 200"),
         "Dialect-aware LM": ("Global 4-gram, beam 200", "Dialect-aware 4-gram, beam 200"), "n-gram order (4 -> 5)": ("Global 4-gram, beam 200", "Global 5-gram, beam 200 (final)"),
         "Overall": ("Zero-shot", "Global 5-gram, beam 200 (final)"), "Beam width (100 -> 200)": ("Global 4-gram, beam 100", "Global 4-gram, beam 200"),
         "Normalization (raw -> standard)": ("Global 5-gram, raw scoring", "Global 5-gram, standard norm"),
         "Normalization (standard -> BnUnicode)": ("Global 5-gram, standard norm", "Global 5-gram, beam 200 (final)")}
rng = np.random.default_rng(42); ok = True
print(f"{'Component':<40}{'t-test p':<12}{'Wilcoxon p':<13}{'Bootstrap CI'}")
for comp, (a, b) in pairs.items():
    diff = W[b] - W[a]; tp = ttest_rel(W[b], W[a]).pvalue; wpv = wilcoxon(W[b], W[a]).pvalue
    boots = np.array([diff[rng.integers(0, 12, 12)].mean() for _ in range(10000)]); lo, hi = np.percentile(boots, [2.5, 97.5])
    e = T10[comp]
    tp_ok = (tp < 1e-4) if e[0] == "<0.0001" else close(tp, e[0], 0.002)
    good = tp_ok and (abs(wpv - e[1]) <= 0.001 if e[1] < 0.01 else abs(wpv - e[1]) <= 0.005) and close(lo, e[2][0], 0.25) and close(hi, e[2][1], 0.25); ok &= good
    print(f"{comp:<40}{tp:<12.3g}{wpv:<13.3g}[{lo:+.1f}, {hi:+.1f}]  {'OK' if good else 'XX'}")
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
