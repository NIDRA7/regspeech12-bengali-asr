"""
Macro/micro WER and CER with utterance-level bootstrap CIs (10,000 resamples), paired component comparisons,
per-dialect CIs. Output: stats_point_estimates.json and printed tables.
"""

import subprocess, sys, os, re, pickle, json, unicodedata, glob
def pipi(a): subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + a)
try: import jiwer
except ImportError: pipi(["jiwer"]); import jiwer
try: from bnunicodenormalizer import Normalizer
except ImportError: pipi(["--no-deps", "bnunicodenormalizer"]); from bnunicodenormalizer import Normalizer
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from transformers import AutoProcessor

P  = "/content/drive/MyDrive/claudefinetuneandklmn"
LM = "/content/drive/MyDrive/dataset/lm_train_only"

td = pickle.load(open(f"{P}/test_logits.pkl", "rb"))
refs_all = [str(r) for r in td["refs"]]
test_df = pd.read_excel("/content/drive/MyDrive/dataset/test.xlsx")
test_df["dialect"] = test_df["file_name"].str.split("_").str[1]
N = len(refs_all); assert N == len(test_df) == 2132
dialects = sorted(test_df["dialect"].unique())
didx = {d: np.array(test_df.index[test_df["dialect"] == d].tolist()) for d in dialects}

PUNCT = set("।,.!?-\"'()[]{}<>:;/\\|@#$%^&*+=~`")
def std(t):
    if pd.isna(t): return " "
    t = unicodedata.normalize("NFC", str(t))
    t = "".join(c if c not in PUNCT else " " for c in t)
    return re.sub(r"\s+", " ", t).strip() or " "
bnorm = Normalizer()
def bn(t):
    if pd.isna(t) or not str(t).strip(): return " "
    t = re.sub(r"[।,.!?\-\"'()\[\]{}<>:;/\\|@#$%^&*+=~`]", " ", str(t))
    w = []
    for x in t.split():
        try:
            n = bnorm(x)["normalized"]
            if n: w.append(n)
        except Exception:
            w.append(x)
    return " ".join(w).strip() or " "
norms = {"none": None, "standard": std, "bnunicode": bn}
Rn = {n: ([f(r) for r in refs_all] if f else refs_all) for n, f in norms.items()}

def load(stage, folder):
    preds = [None] * N
    for d in dialects:
        o = pickle.load(open(f"{folder}/{stage}_{d}.pkl", "rb"))
        for i, p in zip(o["idx"], o["preds"]): preds[i] = p
    assert all(p is not None for p in preds)
    return [p if p.strip() else " " for p in preds]

processor = AutoProcessor.from_pretrained("ai4bharat/indicwav2vec_v1_bengali")
greedy = [processor.batch_decode(np.argmax(l.astype(np.float32), axis=-1)[None], skip_special_tokens=True)[0]
          for l in td["logits"]]
greedy = [p if p.strip() else " " for p in greedy]

bp = glob.glob(P + "/**/baseline_predictions_full.csv", recursive=True)[0]
bdf = pd.read_csv(bp); m = dict(zip(bdf["file_name"], bdf["prediction"].fillna("").astype(str)))
assert all(f in m for f in test_df["file_name"]), "zero-shot file names do not match test.xlsx"
zero = [m[f] if m[f].strip() else " " for f in test_df["file_name"]]

g4_200 = load("global4", f"{LM}/test_preds");  g5_200 = load("global5", f"{LM}/test_preds")
d4_tuned = load("dialect4", f"{LM}/test_preds")
g4_100 = load("global4", f"{LM}/test_preds_beam100")
d4_200 = load("dialect4", f"{LM}/test_preds_dialect_beam200")

S = {"Zero-shot": (zero, "bnunicode"),
     "Fine-tuned, greedy": (greedy, "bnunicode"),
     "Global 4-gram, beam 100": (g4_100, "bnunicode"),
     "Global 4-gram, beam 200": (g4_200, "bnunicode"),
     "Dialect-aware 4-gram, beam 200": (d4_200, "bnunicode"),
     "Dialect-aware 4-gram (tuned beams)": (d4_tuned, "bnunicode"),
     "Global 5-gram, beam 200 (final)": (g5_200, "bnunicode"),
     "Global 5-gram, raw scoring": (g5_200, "none"),
     "Global 5-gram, standard norm": (g5_200, "standard")}
names = list(S)

def counts(preds, nk):
    f = norms[nk]; R = Rn[nk]; Pp = [f(p) for p in preds] if f else preds
    ew, nw, ec, nc = (np.zeros(N) for _ in range(4)); skipped = 0
    for i in range(N):
        try:
            w = jiwer.process_words(R[i], Pp[i]); c = jiwer.process_characters(R[i], Pp[i])
            ew[i] = w.substitutions + w.deletions + w.insertions; nw[i] = w.substitutions + w.deletions + w.hits
            ec[i] = c.substitutions + c.deletions + c.insertions; nc[i] = c.substitutions + c.deletions + c.hits
        except Exception:
            skipped += 1
    return ew, nw, ec, nc, skipped
C = {}
for s in names:
    C[s] = counts(*S[s]); print("counted", s, "(skipped utterances:", C[s][4], ")", flush=True)

PT = {}
for s in names:
    ew, nw, ec, nc, _ = C[s]
    wd = {d: 100 * ew[ix].sum() / nw[ix].sum() for d, ix in didx.items()}
    cd = {d: 100 * ec[ix].sum() / nc[ix].sum() for d, ix in didx.items()}
    PT[s] = dict(macro_wer=np.mean(list(wd.values())), micro_wer=100 * ew.sum() / nw.sum(),
                 macro_cer=np.mean(list(cd.values())), micro_cer=100 * ec.sum() / nc.sum(), wd=wd, cd=cd)
f = PT["Global 5-gram, beam 200 (final)"]
print(f"\nSANITY CHECK final system: macro WER {f['macro_wer']:.1f} (expect 71.8), micro WER {f['micro_wer']:.1f} (expect 74.4), macro CER {f['macro_cer']:.1f} (expect 40.5)", flush=True)

B = 10000; rng = np.random.default_rng(42)
RW = {s: {} for s in names}
for d, ix in didx.items():
    samp = ix[rng.integers(0, len(ix), size=(B, len(ix)))]
    for s in names:
        ew, nw, ec, nc, _ = C[s]
        RW[s][d] = (ew[samp].sum(1), nw[samp].sum(1), ec[samp].sum(1), nc[samp].sum(1))
    print("bootstrapped", d, flush=True)
BR = {}
for s in names:
    BR[s] = dict(
        macro_wer=np.mean([100 * RW[s][d][0] / RW[s][d][1] for d in didx], axis=0),
        micro_wer=100 * sum(RW[s][d][0] for d in didx) / sum(RW[s][d][1] for d in didx),
        macro_cer=np.mean([100 * RW[s][d][2] / RW[s][d][3] for d in didx], axis=0),
        micro_cer=100 * sum(RW[s][d][2] for d in didx) / sum(RW[s][d][3] for d in didx))

ci = lambda a: np.percentile(a, [2.5, 97.5])
def pv(diff):
    p = 2 * min((diff >= 0).mean(), (diff <= 0).mean())
    return "<0.0001" if p <= 1 / B else f"{p:.4f}"

print("\nTABLE A: each system, point estimate [95% bootstrap CI]")
print("| System | Macro WER | Micro WER | Macro CER | Micro CER |\n|---|---|---|---|---|")
for s in names:
    cells = []
    for k in ("macro_wer", "micro_wer", "macro_cer", "micro_cer"):
        lo, hi = ci(BR[s][k]); cells.append(f"{PT[s][k]:.1f} [{lo:.1f}, {hi:.1f}]")
    print(f"| {s} | " + " | ".join(cells) + " |")

comps = [("Fine-tuning (zero-shot to greedy)", "Zero-shot", "Fine-tuned, greedy"),
         ("LM decoding (greedy to global 4-gram)", "Fine-tuned, greedy", "Global 4-gram, beam 200"),
         ("n-gram order (4 to 5)", "Global 4-gram, beam 200", "Global 5-gram, beam 200 (final)"),
         ("Dialect-awareness (global to dialect-aware, beam 200)", "Global 4-gram, beam 200", "Dialect-aware 4-gram, beam 200"),
         ("Beam width (100 to 200, global 4-gram)", "Global 4-gram, beam 100", "Global 4-gram, beam 200"),
         ("Normalization (raw to standard)", "Global 5-gram, raw scoring", "Global 5-gram, standard norm"),
         ("Normalization (standard to BnUnicode)", "Global 5-gram, standard norm", "Global 5-gram, beam 200 (final)"),
         ("Overall (zero-shot to final system)", "Zero-shot", "Global 5-gram, beam 200 (final)")]

def cell(a, b, k):
    diff = BR[b][k] - BR[a][k]; lo, hi = ci(diff)
    return f"{PT[b][k]-PT[a][k]:+.1f} [{lo:+.1f}, {hi:+.1f}], p {pv(diff)}"
def wil(a, b):
    try: return f"{wilcoxon([PT[a]['wd'][d] for d in dialects], [PT[b]['wd'][d] for d in dialects]).pvalue:.2e}"
    except Exception: return "n/a"
print("\nTABLE B: paired change in WER (second minus first; negative = lower error)")
print("| Component | Change in macro WER | Change in micro WER | Wilcoxon p (12 dialects) |\n|---|---|---|---|")
for label, a, b in comps:
    print(f"| {label} | {cell(a,b,'macro_wer')} | {cell(a,b,'micro_wer')} | {wil(a,b)} |")
print("\nTABLE C: paired change in CER")
print("| Component | Change in macro CER | Change in micro CER |\n|---|---|---|")
for label, a, b in comps:
    print(f"| {label} | {cell(a,b,'macro_cer')} | {cell(a,b,'micro_cer')} |")

fin = "Global 5-gram, beam 200 (final)"
print("\nTABLE D: per-dialect 95% CIs, final system")
print("| Dialect | N | WER (%) [CI] | CER (%) [CI] |\n|---|---|---|---|")
for d in dialects:
    w = 100 * RW[fin][d][0] / RW[fin][d][1]; c = 100 * RW[fin][d][2] / RW[fin][d][3]
    (wl, wh), (cl, ch) = ci(w), ci(c)
    print(f"| {d} | {len(didx[d])} | {PT[fin]['wd'][d]:.1f} [{wl:.1f}, {wh:.1f}] | {PT[fin]['cd'][d]:.1f} [{cl:.1f}, {ch:.1f}] |")

json.dump({s: {k: v for k, v in PT[s].items()} for s in names}, open(f"{LM}/stats_point_estimates.json", "w"), indent=2)
print("\nsaved stats_point_estimates.json")
