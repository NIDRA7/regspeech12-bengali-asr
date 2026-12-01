"""
Decode (global 5-gram) and score seeds 43 and 44; builds the seed table (seeds 42, 43, 44).
Output: seed_table.json
"""

import os, re, pickle, json, functools, warnings, logging, time
import numpy as np, pandas as pd, jiwer, kenlm
from bnunicodenormalizer import Normalizer
from pyctcdecode import build_ctcdecoder
from transformers import AutoProcessor
warnings.filterwarnings("ignore"); logging.getLogger("pyctcdecode").setLevel(logging.ERROR)

M  = "/content/drive/MyDrive"
P  = f"{M}/claudefinetuneandklmn"
LM = f"{M}/dataset/lm_train_only"
OUT = f"{LM}/seed_preds"; os.makedirs(OUT, exist_ok=True)

test_df = pd.read_excel(f"{M}/dataset/test.xlsx")
test_df["dialect"] = test_df["file_name"].str.split("_").str[1]
dialects = sorted(test_df["dialect"].unique())
didx = {d: test_df.index[test_df["dialect"] == d].tolist() for d in dialects}
N = len(test_df)

BP = re.compile(r"[।,.!?\-\"'()\[\]{}<>:;/\\|@#$%^&*+=~`]")
bnorm = Normalizer()
@functools.lru_cache(maxsize=None)
def bnw(x):
    try: return bnorm(x)["normalized"] or ""
    except Exception: return x
def bn(t):
    if pd.isna(t) or not str(t).strip(): return " "
    return " ".join(w for w in (bnw(x) for x in BP.sub(" ", str(t)).split()) if w).strip() or " "

processor = AutoProcessor.from_pretrained("ai4bharat/indicwav2vec_v1_bengali")
vocab = sorted(processor.tokenizer.get_vocab().items(), key=lambda x: x[1])
vocab_list = [" " if t == processor.tokenizer.word_delimiter_token else t for t, _ in vocab]
decoder = build_ctcdecoder(labels=vocab_list, kenlm_model_path=f"{LM}/global5_clean5x.bin", alpha=0.3, beta=0.0)

files = {42: f"{P}/test_logits.pkl",
         43: f"{P}/seeds/test_logits_seed43.pkl",
         44: f"{P}/seeds/test_logits_seed44.pkl"}

def final_preds(seed, logits):
    preds = [None] * N
    for d in dialects:
        if seed == 42:
            o = pickle.load(open(f"{LM}/test_preds/global5_{d}.pkl", "rb"))
        else:
            f = f"{OUT}/global5_seed{seed}_{d}.pkl"
            if os.path.exists(f):
                o = pickle.load(open(f, "rb"))
            else:
                t = time.time(); idx = didx[d]
                o = {"idx": idx, "preds": [decoder.decode(logits[i].astype(np.float32), beam_width=200) for i in idx]}
                pickle.dump(o, open(f, "wb"))
                print(f"seed {seed} {d:12s} decoded ({time.time()-t:.0f}s)", flush=True)
        for i, p in zip(o["idx"], o["preds"]): preds[i] = p
    return [p if p.strip() else " " for p in preds]

def score(preds, refs):
    R = [bn(r) for r in refs]; Pp = [bn(p) for p in preds]
    w = [100 * jiwer.wer([R[i] for i in ix], [Pp[i] for i in ix]) for ix in didx.values()]
    c = [100 * jiwer.cer([R[i] for i in ix], [Pp[i] for i in ix]) for ix in didx.values()]
    return dict(macro_wer=float(np.mean(w)), macro_cer=float(np.mean(c)), micro_wer=100 * jiwer.wer(R, Pp))

res = {}
for seed, path in files.items():
    d = pickle.load(open(path, "rb")); logits, refs = d["logits"], d["refs"]; assert len(logits) == N
    greedy = [processor.batch_decode(np.argmax(l.astype(np.float32), -1)[None], skip_special_tokens=True)[0] for l in logits]
    greedy = [p if p.strip() else " " for p in greedy]
    res[seed] = {"greedy": score(greedy, refs), "final": score(final_preds(seed, logits), refs)}
    print("scored seed", seed, flush=True)
    del logits, d

print("\nSeed table, BnUnicodeNormalizer scoring (WER and CER are means over the 12 dialects)")
print("| Seed | Greedy WER | Greedy CER | Final WER | Final CER | Final WER, pooled |\n|---|---|---|---|---|---|")
for s in files:
    g, f = res[s]["greedy"], res[s]["final"]
    print(f"| {s}{' (main)' if s == 42 else ''} | {g['macro_wer']:.2f} | {g['macro_cer']:.2f} | {f['macro_wer']:.2f} | {f['macro_cer']:.2f} | {f['micro_wer']:.2f} |")
def ms(stage, key):
    v = np.array([res[s][stage][key] for s in files]); return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"
print(f"| Mean ± SD | {ms('greedy','macro_wer')} | {ms('greedy','macro_cer')} | {ms('final','macro_wer')} | {ms('final','macro_cer')} | {ms('final','micro_wer')} |")
json.dump({str(k): v for k, v in res.items()}, open(f"{LM}/seed_table.json", "w"), indent=2)
print("\nsaved seed_table.json")
