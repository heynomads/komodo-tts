#!/usr/bin/env python3
"""German voice corpus from the Thorsten-Voice dataset (CC0, Thorsten Müller donated his voice for free German TTS;
licence checked at the source on 6 Dec 2026: Zenodo 10.5281/zenodo.7265581 "Creative Commons Zero v1.0 Universal",
Hugging Face Thorsten-Voice/TV-44kHz-Full tag cc0-1.0).

Same rules as the English Komodo voices:
  - the 44.1 kHz original (TV-44kHz-Full), never a 22 kHz copy; resampled once to 24 kHz (soxr VHQ)
  - only clips that pass the 46 dB clip-SNR gate (p90 - p10 of 20 ms frame dB), quietest first, 2-15 s, >= 3 words
  - one microphone/session family (subset TV-2022.10-Neutral = RODE Podcaster, 2021 recordings) so the voice is one
    consistent recording chain
  - prep as training/prep_corpus.py: 30 ms cosine fades + 150 ms of true silence at the end
  - espeak German through misaki's EspeakG2P, "ʏ" -> "y", only Kokoro's 178 symbols kept (kikiri kokoro_symbols.py)
Output (--out): wavs/, train_list.txt, val_list.txt (wav|IPA|0), OOD_texts.txt (phonemized, >= 60 symbols),
select.tsv (every scored clip), metadata.json.

usage: prep_thorsten.py --out /data/de_thorsten --kikiri $KOMODO_WORK/kikiri [--minutes 120] [--subset TV-2022.10-Neutral]
"""
import argparse
import io
import json
import os
import random
import sys

import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--kikiri", required=True)
ap.add_argument("--subset", default="TV-2022.10-Neutral")
ap.add_argument("--minutes", type=float, default=120.0)
ap.add_argument("--min-snr", type=float, default=46.0)
ap.add_argument("--min-s", type=float, default=2.0)
ap.add_argument("--max-s", type=float, default=15.0)
ap.add_argument("--val-frac", type=float, default=0.03)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

import pyarrow.parquet as pq
import soxr
from huggingface_hub import HfApi, hf_hub_download

REPO = "Thorsten-Voice/TV-44kHz-Full"
SR = 24000
os.makedirs(os.path.join(a.out, "wavs"), exist_ok=True)
dl = os.path.join(a.out, "_parquet")


def clip_snr(y, sr):
    h = int(0.02 * sr); n = len(y) // h
    if n < 50: return None
    e = np.sqrt((y[:n * h].reshape(n, h) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(e + 1e-9)
    return float(np.percentile(db, 90) - np.percentile(db, 10))


def load(b):
    y, sr = sf.read(io.BytesIO(b), dtype="float32")
    return (y.mean(1) if y.ndim > 1 else y), sr


# pass 1: score every clip of the subset (shards stay on disk for pass 2)
files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.startswith(a.subset + "/") and f.endswith(".parquet"))
if not files: sys.exit(f"no parquet files for subset {a.subset}")
rows = []
for f in files:
    p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=dl)
    t = pq.read_table(p, columns=["audio", "text", "durationSeconds", "samplerate", "style"])
    for i in range(t.num_rows):
        r = t.slice(i, 1).to_pylist()[0]
        d = float(r["durationSeconds"] or 0); txt = (r["text"] or "").strip()
        if not (a.min_s <= d <= a.max_s) or len(txt.split()) < 3 or (r["style"] or "neutral") != "neutral":
            continue
        y, sr = load(r["audio"]["bytes"])
        rows.append({"file": p, "row": i, "dur": d, "sr": sr, "snr": clip_snr(y, sr), "text": txt})
    print(f"[score] {f}: {len(rows)} candidates so far", flush=True)
rows = [r for r in rows if r["snr"] is not None]
rows.sort(key=lambda r: -r["snr"])
with open(os.path.join(a.out, "select.tsv"), "w") as fh:
    fh.write("snr_db\tdur_s\tsr\ttext\n")
    for r in rows: fh.write(f"{r['snr']:.1f}\t{r['dur']:.2f}\t{r['sr']}\t{r['text']}\n")
ok = [r for r in rows if r["snr"] >= a.min_snr]
print(f"[score] {len(rows)} scored, {len(ok)} >= {a.min_snr} dB ({sum(r['dur'] for r in ok) / 60:.0f} min), "
      f"median {np.median([r['snr'] for r in rows]):.1f} dB, sample rates {sorted(set(r['sr'] for r in rows))}", flush=True)
chosen, tot = [], 0.0
for r in ok:
    if tot >= a.minutes * 60: break
    chosen.append(r); tot += r["dur"]
if tot < 60 * 60: sys.exit(f"only {tot / 60:.0f} min pass the {a.min_snr} dB gate (need >= 60)")

# phonemes: misaki espeak German, ʏ -> y, Kokoro symbols only
from misaki import espeak
sys.path.insert(0, os.path.join(a.kikiri, "StyleTTS2"))
from kokoro_symbols import symbols  # noqa: E402
SYM = set(symbols)
g2p = espeak.EspeakG2P(language="de")


def phon(text):
    ph = g2p(text); ph = ph[0] if isinstance(ph, tuple) else ph
    ph = ph.replace("ʏ", "y")
    return "".join(c for c in ph if c in SYM)


# pass 2: write the chosen clips (fade + 150 ms silence), group reads by shard
meta, by_file = [], {}
for r in chosen: by_file.setdefault(r["file"], []).append(r)
k = 0
for f, rs in by_file.items():
    t = pq.read_table(f, columns=["audio"])
    for r in rs:
        y, sr = load(t.slice(r["row"], 1).to_pylist()[0]["audio"]["bytes"])
        y = soxr.resample(y, sr, SR, quality="VHQ").astype(np.float32)
        nf = int(0.03 * SR); w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, nf))
        y[:nf] *= w; y[-nf:] *= w[::-1]
        y = np.concatenate([y, np.zeros(int(0.15 * SR), np.float32)])
        ph = phon(r["text"])
        if len(ph) < 10: continue
        name = f"thorsten_{k:05d}.wav"; k += 1
        sf.write(os.path.join(a.out, "wavs", name), y, SR, subtype="PCM_16")
        meta.append({"clip": name, "text": r["text"], "ph": ph, "snr_db": round(r["snr"], 1), "dur": round(len(y) / SR, 2)})
random.seed(a.seed); random.shuffle(meta)
nv = max(20, int(len(meta) * a.val_frac))
with open(os.path.join(a.out, "val_list.txt"), "w") as fh:
    for m in meta[:nv]: fh.write(f"{m['clip']}|{m['ph']}|0\n")
with open(os.path.join(a.out, "train_list.txt"), "w") as fh:
    for m in meta[nv:]: fh.write(f"{m['clip']}|{m['ph']}|0\n")
used = {m["text"] for m in meta}
ood = [r["text"] for r in rows if r["text"] not in used]
random.shuffle(ood)
n_ood = 0
with open(os.path.join(a.out, "OOD_texts.txt"), "w") as fh:
    for t_ in ood:
        p_ = phon(t_)
        if len(p_) >= 60: fh.write(p_ + "\n"); n_ood += 1
        if n_ood >= 500: break
json.dump(meta, open(os.path.join(a.out, "metadata.json"), "w"), ensure_ascii=False, indent=0)
print(f"THORSTEN_PREP_OK clips={len(meta)} train={len(meta) - nv} val={nv} minutes={sum(m['dur'] for m in meta) / 60:.1f} "
      f"snr_median={np.median([m['snr_db'] for m in meta]):.1f} ood={n_ood}", flush=True)
