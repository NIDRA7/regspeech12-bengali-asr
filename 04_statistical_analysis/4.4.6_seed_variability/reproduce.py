"""Reproduce Table 11: WER and CER over three training runs (seeds 42, 43, 44).
Final-system numbers are recomputed from the saved predictions; greedy numbers come from results/seed_table.json (greedy predictions are not stored).
SD is the sample standard deviation (ddof=1). Usage: python reproduce.py"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from stats_utils import *
from paper_values import *
from stats_utils import _pkl

MY = os.path.dirname(os.path.abspath(__file__))

def seed_data(folder, prefix):
    """Seed 43/44 prediction files hold (idx, preds) only; the references are those of the seed-42 files (same test order)."""
    base = _pkl(os.path.join(S1, "stage5_global_5gram_final", "predictions"), "global5"); out = {}
    for f in sorted(glob.glob(os.path.join(folder, prefix + "_*.pkl"))):
        o = pickle.load(open(f, "rb")); d = os.path.basename(f)[:-4].replace(prefix + "_", "")
        ref_idx = pickle.load(open(os.path.join(S1, "stage5_global_5gram_final", "predictions", f"global5_{d}.pkl"), "rb"))["idx"]
        assert list(o["idx"]) == list(ref_idx), "test order differs"
        out[d] = (base[d][0], list(o["preds"]))
    return out
S = json.load(open(os.path.join(HERE, "results", "seed_table.json")))
srcs = {42: (os.path.join(S1, "stage5_global_5gram_final", "predictions"), "global5"),
        43: (os.path.join(MY, "predictions"), "global5_seed43"), 44: (os.path.join(MY, "predictions"), "global5_seed44")}
ok = True; rows = []
print(f"{'Seed':<6}{'Greedy WER':<12}{'Greedy CER':<12}{'Final WER':<11}{'Final CER':<11}{'Final WER micro'}")
for sd, (folder, prefix) in srcs.items():
    data = _pkl(folder, prefix) if sd == 42 else seed_data(folder, prefix)
    p = point(counts(data, "bnunicode")); g = S[str(sd)]["greedy"]; e = T11[sd]
    r = (g["macro_wer"], g["macro_cer"], p["macro_wer"], p["macro_cer"], p["micro_wer"]); rows.append(r)
    good = all(close(a, b, 0.006) for a, b in zip(r, e)); ok &= good
    print(f"{sd:<6}{r[0]:<12.2f}{r[1]:<12.2f}{r[2]:<11.2f}{r[3]:<11.2f}{r[4]:<8.2f} {'OK' if good else 'XX'}")
A = np.array(rows); mean, sdv = A.mean(0), A.std(0, ddof=1)
got = (mean[0], sdv[0], mean[1], sdv[1], mean[2], sdv[2], mean[3], sdv[3], mean[4], sdv[4])
good = all(close(a, b, 0.006) for a, b in zip(got, T11_MEAN_SD)); ok &= good
print("Mean +/- SD: " + "  ".join(f"{got[i]:.2f}+/-{got[i+1]:.2f}" for i in range(0, 10, 2)) + ("  OK" if good else "  XX"))
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
