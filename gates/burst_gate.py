#!/usr/bin/env python3
"""BURST GATE: refuse any render with a loud sustained burst.

Aggressive melody settings once produced ~1 s full-scale screams in the
middle of long renders. Rule we adopted: absolute frame RMS > 0.5 sustained
for >= 100 ms fails the file, and every file passes this gate before a person
listens to it (protect the listener's ears first).

Written for this release from that documented rule.

Usage: burst_gate.py f1.wav [f2.wav ...]   (exit 1 on any burst)
"""
import sys

import numpy as np
import soundfile as sf


def bursts(path, frame_ms=10.0, rms_thr=0.5, min_ms=100.0):
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    fl = int(sr * frame_ms / 1000)
    n = len(y) // fl
    rms = np.sqrt((y[: n * fl].reshape(n, fl) ** 2).mean(1))
    hot = rms > rms_thr
    out, run = [], 0
    need = int(round(min_ms / frame_ms))
    for i, h in enumerate(np.append(hot, False)):
        if h:
            run += 1
        else:
            if run >= need:
                out.append((round((i - run) * frame_ms / 1000, 2), int(run * frame_ms)))
            run = 0
    return out


if __name__ == "__main__":
    bad = 0
    for p in sys.argv[1:]:
        b = bursts(p)
        bad += bool(b)
        print(f"BURST {p.split('/')[-1]:34} {'FAIL ' + str(b[:5]) if b else 'ok'}")
    sys.exit(1 if bad else 0)
