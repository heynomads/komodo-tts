#!/usr/bin/env python3
"""KOKORO TRACK. Turn a gated single-speaker corpus into kikiri/StyleTTS2 training lists.
(Default track: training/official_corpus.py + configs/styletts2_libritts/prep_espeak.py.)

Input  (CORPUS_DIR): 24 kHz mono clips + metadata.jsonl, one JSON object per
       line: {"file": "clip_0001.wav", "text": "..."} for kept clips and
       {"text": "...", "rejected": true} for lines you dropped (their texts
       are reused as out-of-distribution prompts). tools/cut_and_transcribe.py
       writes exactly this format.
Output (TRAIN_DIR): wavs/, train_list.txt, val_list.txt (wav|IPA|0),
       OOD_texts.txt (pre-phonemized).

Steps
  1. 30 ms cosine fade on both clip edges, then 150 ms of true silence at the
     end. A hard edge at every clip end is something the model learns and
     later reproduces as a click/buzz (docs/FINDINGS.md, "hard-cut prep").
  2. Phonemize with misaki's English G2P — Kokoro's own front end — and keep
     only symbols in Kokoro's 178-symbol table (kikiri's kokoro_symbols.py).
     Use --british for a British reader: prep and render MUST use the same
     dialect, or the model learns a spelling/accent mismatch.
  3. Shuffle, hold out ~3% for validation.
  4. OOD texts must be pre-phonemized and >= 60 phonemes each, otherwise
     meldataset's sampling loop can spin forever looking for a long-enough one.

Usage:
    python training/prep_corpus.py --corpus /data/myvoice_corpus \
        --out /data/myvoice --kikiri $KOMODO_WORK/kikiri [--british]
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import soundfile as sf

SR = 24000


def fade_and_pad(w, fade_ms=30, pad_ms=150):
    w = w.astype(np.float32).copy()
    n = int(SR * fade_ms / 1000)
    if n > 0 and len(w) > 2 * n:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n, dtype=np.float32))
        w[:n] *= ramp
        w[-n:] *= ramp[::-1]
    return np.concatenate([w, np.zeros(int(SR * pad_ms / 1000), dtype=np.float32)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="folder with clips + metadata.jsonl")
    ap.add_argument("--out", required=True, help="training folder to create")
    ap.add_argument("--kikiri", required=True, help="kikiri-tts checkout (for kokoro_symbols.py)")
    ap.add_argument("--british", action="store_true", help="en-GB G2P (default en-US)")
    ap.add_argument("--fade-ms", type=float, default=30.0)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--min-phonemes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    sys.path.insert(0, os.path.join(a.kikiri, "training"))
    from kokoro_symbols import symbols, dicts  # noqa: E402
    assert len(symbols) == 178, f"symbol map wrong: {len(symbols)}"
    from misaki import en  # noqa: E402
    g2p = en.G2P(trf=False, british=a.british, fallback=None)

    def phonemize(text):
        ps, _ = g2p(text)
        ps = ps.replace("̃", "")             # strip combining nasal tilde
        kept = "".join(c for c in ps if c in dicts)
        dropped = sorted(set(c for c in ps if c not in dicts))
        return kept, dropped

    wav_dir = os.path.join(a.out, "wavs")
    os.makedirs(wav_dir, exist_ok=True)

    entries, ood_texts = [], []
    with open(os.path.join(a.corpus, "metadata.jsonl")) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("file"):
                entries.append(r)
            elif r.get("rejected") and r.get("text"):
                ood_texts.append(r["text"])
    print(f"accepted={len(entries)} rejected_for_ood={len(ood_texts)}")

    lines, all_dropped, skipped = [], {}, 0
    for r in entries:
        src = os.path.join(a.corpus, r["file"])
        w, sr = sf.read(src, dtype="float32")
        if w.ndim > 1:
            w = w.mean(1)
        assert sr == SR, f"{src}: {sr} Hz — resample to 24 kHz first"
        name = os.path.basename(r["file"])
        sf.write(os.path.join(wav_dir, name), fade_and_pad(w, a.fade_ms), SR, subtype="PCM_16")
        ph, dropped = phonemize(r["text"])
        for d in dropped:
            all_dropped[d] = all_dropped.get(d, 0) + 1
        if len(ph) < a.min_phonemes:
            skipped += 1
            continue
        lines.append(f"{name}|{ph}|0")

    print(f"dropped_symbols={all_dropped}  skipped_short={skipped}")
    random.Random(a.seed).shuffle(lines)
    n_val = max(8, int(a.val_frac * len(lines)))
    val, train = lines[:n_val], lines[n_val:]
    with open(os.path.join(a.out, "train_list.txt"), "w") as f:
        f.write("\n".join(train) + "\n")
    with open(os.path.join(a.out, "val_list.txt"), "w") as f:
        f.write("\n".join(val) + "\n")
    print(f"train={len(train)} val={len(val)}")

    pool = ood_texts
    if len(pool) < 20:
        print("WARNING: <20 rejected texts; falling back to training texts as OOD prompts")
        pool = pool + [r["text"] for r in entries]
    random.Random(a.seed + 1).shuffle(pool)
    ood = []
    for t in pool:
        ph, _ = phonemize(t)
        if len(ph) >= 60:
            ood.append(ph)
        if len(ood) >= 400:
            break
    assert len(ood) >= 20, f"only {len(ood)} OOD lines >= 60 phonemes"
    with open(os.path.join(a.out, "OOD_texts.txt"), "w") as f:
        f.write("\n".join(ood) + "\n")
    print(f"ood={len(ood)}")
    print("PREP_DONE")


if __name__ == "__main__":
    main()
