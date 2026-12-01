"""Helpers shared by the statistics reproduce scripts: loading saved predictions, per-utterance error counts,
paired bootstrap (10,000 resamples of test utterances within each dialect), and the paper values to compare with."""
import os, sys, glob, pickle, json
import numpy as np, pandas as pd, jiwer
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "common"))
from scoring import NORMS
S1 = os.path.join(REPO, "01_stage_wise_performance")
S2 = os.path.join(REPO, "02_normalization_and_decoding_choices", "4.2.2_decoding_choices", "predictions")
STATS = json.load(open(os.path.join(HERE, "results", "stats_point_estimates.json")))

def _pkl(folder, prefix):
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, prefix + "_*.pkl"))):
        o = pickle.load(open(f, "rb")); d = os.path.basename(f)[:-4].replace(prefix + "_", "")
        out[d] = ([str(r) for r in o["refs"]], list(o["preds"]))
    return out

def preds(name):
    """Saved test predictions {dialect: (refs, preds)} for a system."""
    if name == "zero_shot":
        df = pd.read_csv(os.path.join(S1, "stage1_zero_shot", "predictions", "zero_shot_predictions.csv"), keep_default_na=False)
        return {d: (g.reference.tolist(), g.prediction.tolist()) for d, g in df.groupby("dialect")}
    table = {"global4_b200": (os.path.join(S1, "stage3_global_4gram", "predictions"), "global4"),
             "dialect4_tuned": (os.path.join(S1, "stage4_dialect_aware_4gram", "predictions"), "dialect4"),
             "global5": (os.path.join(S1, "stage5_global_5gram_final", "predictions"), "global5"),
             "global4_b100": (os.path.join(S2, "beam100"), "global4"),
             "dialect4_b200": (os.path.join(S2, "dialect_beam200"), "dialect4")}
    return _pkl(*table[name])

def counts(data, norm):
    """Per-utterance (word errors, ref words, char errors, ref chars) for each dialect."""
    f = NORMS[norm]; out = {}
    for d, (refs, hyps) in data.items():
        a = []
        for r, h in zip(refs, hyps):
            r = f(r) if f else r; h = f(h) if f else h
            r = r if str(r).strip() else " "; h = h if isinstance(h, str) and h.strip() else " "
            w = jiwer.process_words(r, h); c = jiwer.process_characters(r, h)
            a.append((w.substitutions + w.deletions + w.insertions, w.hits + w.substitutions + w.deletions,
                      c.substitutions + c.deletions + c.insertions, c.hits + c.substitutions + c.deletions))
        out[d] = np.array(a, dtype=float)
    return out

def point(cnt):
    ds = sorted(cnt)
    mw = np.mean([100 * cnt[d][:, 0].sum() / cnt[d][:, 1].sum() for d in ds]); mc = np.mean([100 * cnt[d][:, 2].sum() / cnt[d][:, 3].sum() for d in ds])
    tot = np.vstack([cnt[d] for d in ds])
    return {"macro_wer": mw, "micro_wer": 100 * tot[:, 0].sum() / tot[:, 1].sum(), "macro_cer": mc, "micro_cer": 100 * tot[:, 2].sum() / tot[:, 3].sum(),
            "wer_d": {d: 100 * cnt[d][:, 0].sum() / cnt[d][:, 1].sum() for d in ds}, "cer_d": {d: 100 * cnt[d][:, 2].sum() / cnt[d][:, 3].sum() for d in ds}}

def bootstrap(systems, B=10000, seed=42):
    """systems: {name: counts}. Same resampled utterances for every system (paired). Returns {name: {metric: array(B)}}"""
    rng = np.random.default_rng(seed); ds = sorted(next(iter(systems.values())))
    acc = {n: {k: [] for k in ("w", "wn", "c", "cn")} for n in systems}
    for d in ds:
        n = len(next(iter(systems.values()))[d]); idx = rng.integers(0, n, size=(B, n))
        for name, cnt in systems.items():
            a = cnt[d]
            for k, j in (("w", 0), ("wn", 1), ("c", 2), ("cn", 3)): acc[name][k].append(a[:, j][idx].sum(1))
    out = {}
    for name, a in acc.items():
        W, WN, C, CN = (np.array(a[k]) for k in ("w", "wn", "c", "cn"))   # (dialects, B)
        out[name] = {"macro_wer": (100 * W / WN).mean(0), "micro_wer": 100 * W.sum(0) / WN.sum(0),
                     "macro_cer": (100 * C / CN).mean(0), "micro_cer": 100 * C.sum(0) / CN.sum(0),
                     "wer_d": 100 * W / WN, "cer_d": 100 * C / CN}
    return out

def ci(x): return np.percentile(x, [2.5, 97.5])
def close(a, b, tol): return abs(a - b) <= tol
