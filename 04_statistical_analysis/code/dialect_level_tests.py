"""
Paired t-test, Wilcoxon signed-rank and bootstrap CI over the 12 per-dialect WER values.
"""

import json
import numpy as np
from scipy.stats import ttest_rel, wilcoxon

LM = "/content/drive/MyDrive/dataset/lm_train_only"
PT = json.load(open(f"{LM}/stats_point_estimates.json"))
dialects = sorted(PT["Zero-shot"]["wd"].keys())
W = {s: np.array([PT[s]["wd"][d] for d in dialects]) for s in PT}

comps = [("Fine-tuning (zero-shot to greedy)", "Zero-shot", "Fine-tuned, greedy"),
         ("LM decoding (greedy to global 4-gram)", "Fine-tuned, greedy", "Global 4-gram, beam 200"),
         ("n-gram order (4 to 5)", "Global 4-gram, beam 200", "Global 5-gram, beam 200 (final)"),
         ("Dialect-awareness (global to dialect-aware, beam 200)", "Global 4-gram, beam 200", "Dialect-aware 4-gram, beam 200"),
         ("Beam width (100 to 200, global 4-gram)", "Global 4-gram, beam 100", "Global 4-gram, beam 200"),
         ("Normalization (raw to standard)", "Global 5-gram, raw scoring", "Global 5-gram, standard norm"),
         ("Normalization (standard to BnUnicode)", "Global 5-gram, standard norm", "Global 5-gram, beam 200 (final)"),
         ("Overall (zero-shot to final system)", "Zero-shot", "Global 5-gram, beam 200 (final)")]

rng = np.random.default_rng(42)
B = 10000
boot = rng.integers(0, len(dialects), size=(B, len(dialects)))

def fmt(p): return "<0.0001" if p < 1e-4 else (f"{p:.4f}" if p >= 1e-3 else f"{p:.2e}")

print("OLD-STYLE TESTS over the 12 dialect WER values (second minus first; negative = lower error)")
print("| Component | Change in mean WER | Paired t-test p | Wilcoxon p | Bootstrap-over-dialects 95% CI of change |")
print("|---|---|---|---|---|")
for label, a, b in comps:
    d = W[b] - W[a]
    try: tp = fmt(ttest_rel(W[b], W[a]).pvalue)
    except Exception: tp = "n/a"
    try: wp = fmt(wilcoxon(W[b], W[a]).pvalue)
    except Exception: wp = "n/a"
    bd = d[boot].mean(axis=1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    print(f"| {label} | {d.mean():+.1f} | {tp} | {wp} | [{lo:+.1f}, {hi:+.1f}] |")

print("\nOLD-STYLE 95% CI of the mean WER (bootstrap over the 12 dialects)")
print("| System | Mean WER | 95% CI |\n|---|---|---|")
for s in ("Zero-shot", "Fine-tuned, greedy", "Global 5-gram, beam 200 (final)"):
    m = W[s][boot].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    print(f"| {s} | {W[s].mean():.1f} | [{lo:.1f}, {hi:.1f}] |")
