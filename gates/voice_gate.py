#!/usr/bin/env python3
"""VOICE GATE: is it still the same voice, and is it alive?

Our first gate only asked "is this speech?" (spectral-centroid spread + RMS
dynamics) and passed renders whose pitch had jumped by 6.9 semitones (a
different person) or collapsed to a flat line (lifeless). This gate holds the
candidate to a REFERENCE render of the accepted voice:

  same_pitch   median F0 within +-1.5 semitones of the reference
  alive_pitch  F0 spread (semitones) between 0.7x and 2.0x the reference's
               (catches dead AND wild pitch)
  voiced       voiced-frame share within 15 points of the reference
  speech       the drone check: spectral-centroid std > 250 and RMS
               max/mean > 2 (a drone measures ~<150 and ~1.1)

Validated against known-bad files before use: it rejected 4/4 renders a
listener had rejected as unnatural and accepted 4/4 good ones †. Every gate should
be validated against a known-BAD example; one that has never rejected
anything is decoration. († = measured on our internal voices; see README.)

Usage:
  voice_gate.py <reference.wav> <candidate.wav> [candidate.wav ...]
  voice_gate.py --speech-only <file.wav> [file.wav ...]     (drone check only)
Exit 1 if any candidate fails.
"""
import sys

import librosa
import numpy as np


def probe(path):
    y, sr = librosa.load(path, sr=24000)
    f0, _, _ = librosa.pyin(y, fmin=70, fmax=500, sr=sr)
    v = f0[~np.isnan(f0)]
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    rms = librosa.feature.rms(y=y)[0]
    out = {"cstd": float(cent.std()), "dyn": float(rms.max() / (rms.mean() + 1e-9)), "secs": len(y) / sr}
    if len(v) < 10:
        return out, False
    out.update(med=float(np.median(v)), std_st=float((12 * np.log2(v / np.median(v))).std()),
               voiced=float(len(v) / len(f0)))
    return out, True


def is_speech(p):
    return p["cstd"] > 250 and p["dyn"] > 2


def main(argv):
    if argv and argv[0] == "--speech-only":
        fails = 0
        for path in argv[1:]:
            p, _ = probe(path)
            ok = is_speech(p)
            fails += not ok
            print(f"{path.split('/')[-1]:<28} cstd={p['cstd']:.0f} dyn={p['dyn']:.1f} {p['secs']:.1f}s  "
                  f"{'SPEECH' if ok else 'FAIL: drone'}")
        return 1 if fails else 0

    ref, ok = probe(argv[0])
    if not ok:
        print("GATE ERROR: reference has no voiced frames")
        return 1
    print(f"REF {argv[0].split('/')[-1]}: F0med={ref['med']:.0f} std={ref['std_st']:.2f}st "
          f"voiced={100 * ref['voiced']:.0f}%")
    fails = 0
    for path in argv[1:]:
        p, ok = probe(path)
        name = path.split("/")[-1]
        if not ok:
            print(f"{name:<28} FAIL: no voiced frames")
            fails += 1
            continue
        semitones = abs(12 * np.log2(p["med"] / ref["med"]))
        checks = {
            "same_pitch": semitones <= 1.5,
            "alive_pitch": 0.7 * ref["std_st"] <= p["std_st"] <= 2.0 * ref["std_st"],
            "voiced": abs(p["voiced"] - ref["voiced"]) <= 0.15,
            "speech": is_speech(p),
        }
        bad = [k for k, good in checks.items() if not good]
        status = "PASS" if not bad else "FAIL:" + ",".join(bad)
        print(f"{name:<28} F0med={p['med']:>4.0f} ({semitones:+.2f}st) std={p['std_st']:.2f}st "
              f"voiced={100 * p['voiced']:.0f}% cstd={p['cstd']:.0f} {p['secs']:.1f}s  {status}")
        fails += bool(bad)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
