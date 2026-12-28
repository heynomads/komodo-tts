#!/usr/bin/env python3
"""Make a sealed blind listening pack. The ear is the only quality gate we
trust, and only when it cannot see the labels.

  - every file is loudness-matched (RMS of its louder half) and resampled to 24 kHz
  - every file is cut to the SAME relative window and the SAME length
    (length differences leak identity); --start/--seconds choose the window —
    put it where the artifacts live (sentence ends, stretched words, quiet passages)
  - labels are shuffled with a seeded RNG and written to KEY.json, which you
    keep closed until the verdict is in
  - include a CONTROL: the same file twice, or a real recording. A listener
    (human or machine) who hears a difference between a file and itself
    voids that round.

Written for this release from our listening protocol.

Usage:
    python tools/blind_pack.py --out pack/ --seed 7 --start 0.25 --seconds 40 \
        A=renders/run1.wav B=renders/run2.wav REAL=source/clip.wav
Writes pack/BLIND_1.wav ... pack/BLIND_n.wav and pack/KEY.json.
"""
import argparse
import json
import os
import random

import librosa
import numpy as np
import soundfile as sf

SR = 24000


def loud_rms(y):
    fr = librosa.util.frame(y, frame_length=1024, hop_length=256)
    e = np.sqrt((fr ** 2).mean(0))
    return float(e[e >= np.percentile(e, 50)].mean() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+", help="LABEL=path.wav")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=float, default=0.0, help="window start as a fraction of each file")
    ap.add_argument("--seconds", type=float, default=0.0, help="window length (0 = shortest file)")
    ap.add_argument("--target-rms", type=float, default=0.05)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    items = [it.split("=", 1) for it in a.items]
    audio = {}
    for label, path in items:
        y, _ = librosa.load(path, sr=SR, mono=True)
        audio[label] = y * (a.target_rms / loud_rms(y))
    shortest = min(len(y) for y in audio.values()) / SR
    seconds = min(a.seconds or shortest, shortest)
    n = int(seconds * SR)
    labels = [lab for lab, _ in items]
    random.Random(a.seed).shuffle(labels)
    key = {}
    for i, label in enumerate(labels, 1):
        y = audio[label]
        s = int(a.start * max(0, len(y) - n))
        clip = np.clip(y[s:s + n], -1, 1)
        fade = int(0.01 * SR)
        clip[:fade] *= np.linspace(0, 1, fade)
        clip[-fade:] *= np.linspace(1, 0, fade)
        name = f"BLIND_{i}.wav"
        sf.write(os.path.join(a.out, name), clip, SR, subtype="PCM_16")
        key[name] = dict(label=label, source=dict(items)[label])
    json.dump({"seed": a.seed, "seconds": round(seconds, 2), "key": key},
              open(os.path.join(a.out, "KEY.json"), "w"), indent=1)
    print(f"wrote {len(key)} blind files ({seconds:.1f} s each) to {a.out}; KEY.json stays closed until the verdict")


if __name__ == "__main__":
    main()
