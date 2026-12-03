"""
Analyses: word-level S/D/I, OOV rate, audio duration, LM effect on deletions, character-category ratios,
training size vs WER. Output: analyses_results.json.
NOTE: the second half (after the marker) was run as a separate notebook cell and needs the variables
from the first half (same session).
"""

import subprocess, sys, os, re, pickle, json, functools, warnings
def pipi(a): subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + a)
try: import jiwer
except ImportError: pipi(["jiwer"]); import jiwer
try: from bnunicodenormalizer import Normalizer
except ImportError: pipi(["--no-deps", "bnunicodenormalizer"]); from bnunicodenormalizer import Normalizer
try: import soundfile as sf
except ImportError: pipi(["soundfile"]); import soundfile as sf
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from transformers import AutoProcessor
warnings.filterwarnings("ignore")

P  = "/content/drive/MyDrive/claudefinetuneandklmn"
LM = "/content/drive/MyDrive/dataset/lm_train_only"
B  = "/content/drive/MyDrive/dataset"
OUT = f"{LM}/analyses"; os.makedirs(OUT, exist_ok=True)

# ---------- data ----------
td = pickle.load(open(f"{P}/test_logits.pkl", "rb"))
refs_raw = [str(r) for r in td["refs"]]
test_df = pd.read_excel(f"{B}/test.xlsx")
test_df["dialect"] = test_df["file_name"].str.split("_").str[1]
N = len(refs_raw); assert N == len(test_df) == 2132
dialects = sorted(test_df["dialect"].unique())
didx = {d: test_df.index[test_df["dialect"] == d].tolist() for d in dialects}

# ---------- BnUnicode normalization (cached) ----------
PUNCT_RE = re.compile(r"[।,.!?\-\"'()\[\]{}<>:;/\\|@#$%^&*+=~`]")
bnorm = Normalizer()
@functools.lru_cache(maxsize=None)
def bnw(x):
    try:
        n = bnorm(x)["normalized"]
        return n if n else ""
    except Exception:
        return x
def bn(t):
    if pd.isna(t) or not str(t).strip(): return " "
    t = PUNCT_RE.sub(" ", str(t))
    return " ".join(w for w in (bnw(x) for x in t.split()) if w).strip() or " "

# ---------- predictions: final system and greedy ----------
def load_stage(stage, folder):
    preds = [None] * N
    for d in dialects:
        o = pickle.load(open(f"{folder}/{stage}_{d}.pkl", "rb"))
        for i, p in zip(o["idx"], o["preds"]): preds[i] = p
    assert all(p is not None for p in preds)
    return [p if p.strip() else " " for p in preds]
final_raw = load_stage("global5", f"{LM}/test_preds")
processor = AutoProcessor.from_pretrained("ai4bharat/indicwav2vec_v1_bengali")
greedy_raw = [processor.batch_decode(np.argmax(l.astype(np.float32), axis=-1)[None], skip_special_tokens=True)[0]
              for l in td["logits"]]
R   = [bn(r) for r in refs_raw]
Fin = [bn(p) for p in final_raw]
Gre = [bn(p if p.strip() else " ") for p in greedy_raw]
print("predictions ready", flush=True)

# ---------- training vocabulary (training text only) ----------
train_df = pd.read_excel(f"{B}/train.xlsx").dropna(subset=["transcripts"])
train_df["dialect"] = train_df["file_name"].str.split("_").str[1]
vocab = set(w for t in train_df["transcripts"] for w in bn(t).split())
print("training vocabulary:", len(vocab), "words", flush=True)

# ---------- per-utterance statistics ----------
def utt_stats(Rr, Hy):
    ew, nw, sb, dl, ins = (np.zeros(N) for _ in range(5))
    words, status, bad = [], [], 0
    for i in range(N):
        refw = Rr[i].split(); words.append(refw)
        o = jiwer.process_words(Rr[i], Hy[i])
        sb[i], dl[i], ins[i] = o.substitutions, o.deletions, o.insertions
        nw[i] = o.substitutions + o.deletions + o.hits
        ew[i] = sb[i] + dl[i] + ins[i]
        st = [None] * len(refw)
        try:
            for ch in o.alignments[0]:
                lab = {"equal": "hit", "substitute": "sub", "delete": "del"}.get(ch.type)
                if lab:
                    for k in range(ch.ref_start_idx, ch.ref_end_idx): st[k] = lab
        except Exception:
            bad += 1
        status.append(st)
    return dict(ew=ew, nw=nw, sb=sb, dl=dl, ins=ins, words=words, status=status, bad=bad)
SF, SG = utt_stats(R, Fin), utt_stats(R, Gre)
print("alignment failures:", SF["bad"], SG["bad"], flush=True)

def dsum(S, key, d): return S[key][didx[d]].sum()
wer_d = {d: 100 * dsum(SF, "ew", d) / dsum(SF, "nw", d) for d in dialects}
cer_d = {d: 100 * jiwer.cer([R[i] for i in didx[d]], [Fin[i] for i in didx[d]]) for d in dialects}
print(f"SANITY: macro WER {np.mean(list(wer_d.values())):.1f} (expect 71.8), macro CER {np.mean(list(cer_d.values())):.1f} (expect 40.5)\n", flush=True)

# ================= 1. word-level errors =================
print("TABLE 1. Word-level errors, final system (% of reference words)")
print("| Dialect | Test utterances | Substitutions | Deletions | Insertions | WER |\n|---|---|---|---|---|---|")
for d in sorted(dialects, key=lambda x: wer_d[x]):
    n = dsum(SF, "nw", d)
    print(f"| {d} | {len(didx[d])} | {100*dsum(SF,'sb',d)/n:.1f} | {100*dsum(SF,'dl',d)/n:.1f} | {100*dsum(SF,'ins',d)/n:.1f} | {wer_d[d]:.1f} |")
tot = SF["sb"].sum() + SF["dl"].sum() + SF["ins"].sum()
print(f"\nShare of all errors: substitutions {100*SF['sb'].sum()/tot:.1f}%, deletions {100*SF['dl'].sum()/tot:.1f}%, insertions {100*SF['ins'].sum()/tot:.1f}%\n")

# ================= 2. character categories =================
VOWEL_SIGNS = set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc")
INDEP = set("\u0985\u0986\u0987\u0988\u0989\u098a\u098b\u098f\u0990\u0993\u0994")
def char_classes(text):
    c = {"Vowel signs": 0, "Simple consonants": 0, "Nukta-bearing characters": 0, "Conjunct consonants": 0, "Independent vowels": 0}
    for ch in text:
        if ch in VOWEL_SIGNS: c["Vowel signs"] += 1
        elif ch == "\u09bc": c["Nukta-bearing characters"] += 1
        elif ch == "\u09cd": c["Conjunct consonants"] += 1
        elif ch in INDEP: c["Independent vowels"] += 1
        elif "\u0995" <= ch <= "\u09b9": c["Simple consonants"] += 1
    return c
rc, pc = char_classes(" ".join(R)), char_classes(" ".join(Fin))
print("TABLE 2. Character-category production ratios, final system")
print("| Character category | In reference | In output | Production ratio |\n|---|---|---|---|")
for k in rc: print(f"| {k} | {rc[k]} | {pc[k]} | {pc[k]/rc[k]:.3f} |")

# ================= 3. training size =================
trn = train_df.groupby("dialect").size().to_dict()
x = [trn[d] for d in dialects]; y = [wer_d[d] for d in dialects]
print("\nTABLE 3. Training-set size and WER")
print("| Dialect | Training utterances | WER |\n|---|---|---|")
for d in sorted(dialects, key=lambda z: wer_d[z]): print(f"| {d} | {trn[d]} | {wer_d[d]:.1f} |")
pr, pp = pearsonr(x, y); sr, sp_ = spearmanr(x, y)
print(f"\nPearson r = {pr:.3f} (p = {pp:.3f}); Spearman rho = {sr:.3f} (p = {sp_:.3f})")

# ================= 4. dialect groups =================
groups = [("Rarhi / Central", ["tangail", "narail"]), ("Bangali / East-Central", ["comilla", "narsingdi", "barishal", "habiganj"]),
          ("Sylheti", ["sylhet"]), ("Kamta / Rangpuri", ["rangpur"]), ("Chittagonian", ["chittagong", "sandwip", "noakhali"]),
          ("Other / uncertain", ["kishoreganj"])]
print("\nTABLE 4. Mean WER and CER by dialect group, final system")
print("| Dialect group | Member dialects | WER | CER |\n|---|---|---|---|")
for g, m in groups:
    print(f"| {g} | {', '.join(m)} | {np.mean([wer_d[d] for d in m]):.1f} | {np.mean([cer_d[d] for d in m]):.1f} |")

# ================= 5. causes: OOV, duration, deletions =================
def dur(f):
    for folder in (f"{B}/test", f"{B}/clean_audio"):
        p = f"{folder}/{f}"
        if os.path.exists(p):
            try: return sf.info(p).duration
            except Exception: pass
    return np.nan
durs = np.array([dur(f) for f in test_df["file_name"]])
print(f"\nDurations found: {int(np.isfinite(durs).sum())} of {N}", flush=True)
oov_n = np.array([sum(1 for w in ws if w not in vocab) for ws in SF["words"]])
oov_rate = oov_n / np.maximum(SF["nw"], 1)

print("\nTABLE 5. Possible causes of difficulty, per dialect")
print("| Dialect | OOV rate (%) | Mean duration (s) | Words per second | Deletions, greedy (%) | Deletions, final (%) | Change | WER |\n|---|---|---|---|---|---|---|---|")
D = {}
for d in sorted(dialects, key=lambda z: wer_d[z]):
    ix = didx[d]; n = SF["nw"][ix].sum()
    D[d] = dict(oov=100 * oov_n[ix].sum() / n, dur=np.nanmean(durs[ix]), wps=n / np.nansum(durs[ix]),
                dg=100 * SG["dl"][ix].sum() / SG["nw"][ix].sum(), df=100 * SF["dl"][ix].sum() / n)
    D[d]["chg"] = D[d]["df"] - D[d]["dg"]
    print(f"| {d} | {D[d]['oov']:.1f} | {D[d]['dur']:.1f} | {D[d]['wps']:.2f} | {D[d]['dg']:.1f} | {D[d]['df']:.1f} | {D[d]['chg']:+.1f} | {wer_d[d]:.1f} |")

print("\nTABLE 6. What happens to each reference word (OOV = not in the training vocabulary)")
print("| System | Word type | Words | Correct (%) | Substituted (%) | Deleted (%) |\n|---|---|---|---|---|---|")
for name, S in (("Greedy", SG), ("Final (5-gram)", SF)):
    cnt = {True: {"hit": 0, "sub": 0, "del": 0}, False: {"hit": 0, "sub": 0, "del": 0}}
    for ws, st in zip(S["words"], S["status"]):
        for w, lab in zip(ws, st):
            if lab: cnt[w not in vocab][lab] += 1
    for oov in (False, True):
        c = cnt[oov]; t = sum(c.values())
        print(f"| {name} | {'OOV' if oov else 'In vocabulary'} | {t} | {100*c['hit']/t:.1f} | {100*c['sub']/t:.1f} | {100*c['del']/t:.1f} |")

print("\nTABLE 7. Spearman correlations (rho, p)")
print("| Relationship | Across 12 dialects | Across 2,132 utterances | Mean within-dialect rho |\n|---|---|---|---|")
ok = np.isfinite(durs)
u_wer = SF["ew"] / np.maximum(SF["nw"], 1); u_del = SF["dl"] / np.maximum(SF["nw"], 1)
ug = SG["dl"] / np.maximum(SG["nw"], 1); u_chg = u_del - ug
def rel(label, dx, dy, ux, uy):
    r1, p1 = spearmanr(dx, dy)
    m = np.isfinite(ux) & np.isfinite(uy); r2, p2 = spearmanr(ux[m], uy[m])
    ws = []
    for d in dialects:
        ix = np.array(didx[d]); mm = np.isfinite(ux[ix]) & np.isfinite(uy[ix])
        if mm.sum() >= 10:
            try: ws.append(spearmanr(ux[ix][mm], uy[ix][mm])[0])
            except Exception: pass
    print(f"| {label} | {r1:+.2f} (p = {p1:.3f}) | {r2:+.2f} (p = {p2:.3g}) | {np.nanmean(ws):+.2f} |")
dd = sorted(dialects)
v = lambda k: [D[d][k] for d in dd]
rel("OOV rate vs WER", v("oov"), [wer_d[d] for d in dd], oov_rate, u_wer)
rel("OOV rate vs deletion rate", v("oov"), v("df"), oov_rate, u_del)
rel("Duration vs WER", v("dur"), [wer_d[d] for d in dd], durs, u_wer)
rel("Duration vs deletion rate", v("dur"), v("df"), durs, u_del)
rel("OOV rate vs change in deletions (final minus greedy)", v("oov"), v("chg"), oov_rate, u_chg)

json.dump({"wer_per_dialect": wer_d, "cer_per_dialect": cer_d, "causes": D, "char_ref": rc, "char_out": pc,
           "train_size": {d: int(trn[d]) for d in dialects}}, open(f"{OUT}/analyses_results.json", "w"), indent=2, default=float)
print("\nsaved analyses_results.json")

# ---------------- second part (character categories, correlations) ----------------
import os, json
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
import soundfile as sf

assert "SF" in globals() and "vocab" in globals(), "Session was reset - run the full analyses cell again"

# ================= 2. character categories (fixed) =================
VOWEL_SIGNS = set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc")
INDEP = set("\u0985\u0986\u0987\u0988\u0989\u098a\u098b\u098f\u0990\u0993\u0994")
NUKTA_PRECOMPOSED = set("\u09dc\u09dd\u09df")      # ড় ঢ় য় (BnUnicode merges letter + nukta)
def char_classes(text):
    c = {"Vowel signs": 0, "Simple consonants": 0, "Nukta-bearing characters": 0, "Conjunct consonants": 0, "Independent vowels": 0}
    for ch in text:
        if ch in VOWEL_SIGNS: c["Vowel signs"] += 1
        elif ch == "\u09bc" or ch in NUKTA_PRECOMPOSED: c["Nukta-bearing characters"] += 1
        elif ch == "\u09cd": c["Conjunct consonants"] += 1
        elif ch in INDEP: c["Independent vowels"] += 1
        elif "\u0995" <= ch <= "\u09b9": c["Simple consonants"] += 1
    return c
rc, pc = char_classes(" ".join(R)), char_classes(" ".join(Fin))
print("TABLE 2. Character-category production ratios, final system")
print("| Character category | In reference | In output | Production ratio |\n|---|---|---|---|")
for k in rc:
    ratio = f"{pc[k]/rc[k]:.3f}" if rc[k] else "n/a"
    print(f"| {k} | {rc[k]} | {pc[k]} | {ratio} |")

# ================= 3. training size =================
trn = train_df.groupby("dialect").size().to_dict()
x = [trn[d] for d in dialects]; y = [wer_d[d] for d in dialects]
print("\nTABLE 3. Training-set size and WER")
print("| Dialect | Training utterances | WER |\n|---|---|---|")
for d in sorted(dialects, key=lambda z: wer_d[z]): print(f"| {d} | {trn[d]} | {wer_d[d]:.1f} |")
pr, pp = pearsonr(x, y); sr, sp_ = spearmanr(x, y)
print(f"\nPearson r = {pr:.3f} (p = {pp:.3f}); Spearman rho = {sr:.3f} (p = {sp_:.3f})")

# ================= 4. dialect groups =================
groups = [("Rarhi / Central", ["tangail", "narail"]), ("Bangali / East-Central", ["comilla", "narsingdi", "barishal", "habiganj"]),
          ("Sylheti", ["sylhet"]), ("Kamta / Rangpuri", ["rangpur"]), ("Chittagonian", ["chittagong", "sandwip", "noakhali"]),
          ("Other / uncertain", ["kishoreganj"])]
print("\nTABLE 4. Mean WER and CER by dialect group, final system")
print("| Dialect group | Member dialects | WER | CER |\n|---|---|---|---|")
for g, m in groups:
    print(f"| {g} | {', '.join(m)} | {np.mean([wer_d[d] for d in m]):.1f} | {np.mean([cer_d[d] for d in m]):.1f} |")

# ================= 5. causes: OOV, duration, deletions =================
def dur(f):
    for folder in (f"{B}/test", f"{B}/clean_audio"):
        p = f"{folder}/{f}"
        if os.path.exists(p):
            try: return sf.info(p).duration
            except Exception: pass
    return np.nan
durs = np.array([dur(f) for f in test_df["file_name"]])
print(f"\nDurations found: {int(np.isfinite(durs).sum())} of {len(durs)}", flush=True)
oov_n = np.array([sum(1 for w in ws if w not in vocab) for ws in SF["words"]])
oov_rate = oov_n / np.maximum(SF["nw"], 1)

print("\nTABLE 5. Possible causes of difficulty, per dialect")
print("| Dialect | OOV rate (%) | Mean duration (s) | Words per second | Deletions, greedy (%) | Deletions, final (%) | Change | WER |\n|---|---|---|---|---|---|---|---|")
D = {}
for d in sorted(dialects, key=lambda z: wer_d[z]):
    ix = didx[d]; n = SF["nw"][ix].sum()
    D[d] = dict(oov=100 * oov_n[ix].sum() / n, dur=np.nanmean(durs[ix]), wps=n / np.nansum(durs[ix]),
                dg=100 * SG["dl"][ix].sum() / SG["nw"][ix].sum(), df=100 * SF["dl"][ix].sum() / n)
    D[d]["chg"] = D[d]["df"] - D[d]["dg"]
    print(f"| {d} | {D[d]['oov']:.1f} | {D[d]['dur']:.1f} | {D[d]['wps']:.2f} | {D[d]['dg']:.1f} | {D[d]['df']:.1f} | {D[d]['chg']:+.1f} | {wer_d[d]:.1f} |")

print("\nTABLE 6. What happens to each reference word (OOV = not in the training vocabulary)")
print("| System | Word type | Words | Correct (%) | Substituted (%) | Deleted (%) |\n|---|---|---|---|---|---|")
for name, S in (("Greedy", SG), ("Final (5-gram)", SF)):
    cnt = {True: {"hit": 0, "sub": 0, "del": 0}, False: {"hit": 0, "sub": 0, "del": 0}}
    for ws, st in zip(S["words"], S["status"]):
        for w, lab in zip(ws, st):
            if lab: cnt[w not in vocab][lab] += 1
    for oov in (False, True):
        c = cnt[oov]; t = sum(c.values())
        print(f"| {name} | {'OOV' if oov else 'In vocabulary'} | {t} | {100*c['hit']/t:.1f} | {100*c['sub']/t:.1f} | {100*c['del']/t:.1f} |")

print("\nTABLE 7. Spearman correlations (rho, p)")
print("| Relationship | Across 12 dialects | Across 2,132 utterances | Mean within-dialect rho |\n|---|---|---|---|")
u_wer = SF["ew"] / np.maximum(SF["nw"], 1); u_del = SF["dl"] / np.maximum(SF["nw"], 1)
ug = SG["dl"] / np.maximum(SG["nw"], 1); u_chg = u_del - ug
def rel(label, dx, dy, ux, uy):
    r1, p1 = spearmanr(dx, dy)
    m = np.isfinite(ux) & np.isfinite(uy); r2, p2 = spearmanr(ux[m], uy[m])
    ws = []
    for d in dialects:
        ix = np.array(didx[d]); mm = np.isfinite(ux[ix]) & np.isfinite(uy[ix])
        if mm.sum() >= 10:
            try: ws.append(spearmanr(ux[ix][mm], uy[ix][mm])[0])
            except Exception: pass
    print(f"| {label} | {r1:+.2f} (p = {p1:.3f}) | {r2:+.2f} (p = {p2:.3g}) | {np.nanmean(ws):+.2f} |")
dd = sorted(dialects)
v = lambda k: [D[d][k] for d in dd]
rel("OOV rate vs WER", v("oov"), [wer_d[d] for d in dd], oov_rate, u_wer)
rel("OOV rate vs deletion rate", v("oov"), v("df"), oov_rate, u_del)
rel("Duration vs WER", v("dur"), [wer_d[d] for d in dd], durs, u_wer)
rel("Duration vs deletion rate", v("dur"), v("df"), durs, u_del)
rel("OOV rate vs change in deletions (final minus greedy)", v("oov"), v("chg"), oov_rate, u_chg)

json.dump({"wer_per_dialect": wer_d, "cer_per_dialect": cer_d, "causes": D, "char_ref": rc, "char_out": pc,
           "train_size": {d: int(trn[d]) for d in dialects}}, open(f"{OUT}/analyses_results.json", "w"), indent=2, default=float)
print("\nsaved analyses_results.json")
