#!/usr/bin/env python3
"""Detect per-word voice dropouts ("loses its voice for ~0.1 s").

An event is a run of UNVOICED frames lasting 20-130 ms, flanked by voiced
speech, where energy stays high (> 0.35 x the median voiced RMS, so it is not
a pause) and noise content stays low (zero-crossing rate < 0.15 — without this
criterion, ordinary s/t consonants produced 94% false positives).

Use it on SYNTHETIC corpora (and on renders). On one real human voice it
false-rejected 46% of clips †: breathy, glottal delivery reads as "dropout" to
it. Known blind spot: a voice that thins out without fully losing tone.
Always ear-check a random sample of its REJECTS before trusting it on a new
source type.

usage: slip_detect.py <wav> [<wav>...]
(† = measured on our internal voices; see README.)
"""
import sys

import librosa
import numpy as np

HOP = 512


def events(path):
    y, sr = librosa.load(path, sr=24000, mono=True)
    f0, vflag, vprob = librosa.pyin(y, fmin=50, fmax=400, sr=sr, frame_length=2048, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=2048, hop_length=HOP)[0]
    n = min(len(vflag), len(rms), len(zcr))
    vflag, rms, zcr = vflag[:n], rms[:n], zcr[:n]
    med_v = np.median(rms[vflag == True]) if (vflag == True).any() else 0.0  # noqa: E712
    evs = []
    i = 0
    fdur = HOP / sr
    while i < n:
        if not vflag[i]:
            j = i
            while j < n and not vflag[j]:
                j += 1
            dur = (j - i) * fdur
            if 0.02 <= dur <= 0.13:
                pre = vflag[max(0, i - 4):i]
                post = vflag[j:j + 4]
                if len(pre) >= 3 and pre.all() and len(post) >= 3 and post.all():
                    if np.mean(rms[i:j]) > 0.35 * med_v and np.mean(zcr[i:j]) < 0.15:
                        evs.append((round(i * fdur, 2), round(dur * 1000)))
            i = j
        else:
            i += 1
    return evs


if __name__ == "__main__":
    for p in sys.argv[1:]:
        found = events(p)
        print(f"SLIPS {p} count={len(found)} {found[:12]}", flush=True)
