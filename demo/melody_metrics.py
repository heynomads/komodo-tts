#!/usr/bin/env python3
"""Pitch-movement numbers for the Komodo delivery comparison (any Python with numpy, soundfile, librosa).

Per render: voiced F0 by YIN (80-400 Hz, 24 kHz); pitch spread = std of voiced F0 in semitones
(monotone speech sits low); sentence-centre spread = std of per-phrase median F0 in semitones
(phrases split at silences >= 0.25 s). Prints one table, variant x text.
usage: melody_metrics.py <root holding rend_<variant>/<text>/session.wav>
"""
import glob, os, sys
import numpy as np, soundfile as sf, librosa

root = sys.argv[1]
rows = {}
for f in sorted(glob.glob(os.path.join(root, "rend_*", "*", "session.wav"))):
    var = os.path.basename(os.path.dirname(os.path.dirname(f)))[5:]
    txt = os.path.basename(os.path.dirname(f))
    y, sr = sf.read(f, dtype="float32")
    hop = 256
    f0 = librosa.yin(y, fmin=80, fmax=400, sr=sr, frame_length=1024, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0][: len(f0)]
    voiced = (rms > 0.02) & (f0 > 80) & (f0 < 400)
    st = 12 * np.log2(f0[voiced] / 100.0)
    # phrases: runs of frames separated by >= 0.25 s of near-silence
    quiet = rms < 0.005
    gap = int(0.25 * sr / hop); meds, cur, q = [], [], 0
    for i in range(len(f0)):
        if quiet[i]:
            q += 1
            if q >= gap and cur:
                if len(cur) > 10: meds.append(np.median(cur))
                cur = []
        else:
            q = 0
            if voiced[i]: cur.append(12 * np.log2(f0[i] / 100.0))
    if len(cur) > 10: meds.append(np.median(cur))
    rows[(var, txt)] = (float(np.std(st)), float(np.std(meds)) if len(meds) > 1 else 0.0, len(meds),
                        float(100 * 2 ** (np.median(st) / 12)), len(y) / sr)

vars_ = sorted({v for v, _ in rows}, key=lambda v: ["calm", "halflock", "unlocked", "lively", "vivid"].index(v)
               if v in ["calm", "halflock", "unlocked", "lively", "vivid"] else 9)
txts = sorted({t for _, t in rows})
print("pitch spread (semitones std of voiced F0) | phrase-centre spread (semitones) | median Hz | seconds")
for v in vars_:
    cells = [rows[(v, t)] for t in txts if (v, t) in rows]
    print(f"{v:9s} spread {np.mean([c[0] for c in cells]):.2f}  phrase {np.mean([c[1] for c in cells]):.2f}  "
          f"median {np.mean([c[3] for c in cells]):.0f} Hz  total {sum(c[4] for c in cells):.0f} s")
    for t in txts:
        if (v, t) in rows:
            c = rows[(v, t)]
            print(f"   {t:10s} spread {c[0]:.2f}  phrase {c[1]:.2f} (n={c[2]})  median {c[3]:.0f} Hz  {c[4]:.1f} s")
