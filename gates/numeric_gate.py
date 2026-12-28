#!/usr/bin/env python3
"""Numeric pre-listen gate: catches catastrophes, never grades quality.

No language model in the loop — an LLM "listener" once approved a file with
no speech in it as "clear voice". This checks what catches broken renders:
speech-like energy dynamics, harmonic structure in loud frames, voiced
energy, silence share and clipping.

It is a floor, not a verdict: it has passed wordless babble. Pair it with
gates/asr_gate.py (are the words there?) and gates/voice_gate.py (is it the
same voice, alive?), then let a blind human ear decide.

Usage: numeric_gate.py f1.wav [f2.wav ...]   (16-bit PCM WAV; exit 1 on any fail)
"""
import os
import sys
import wave

import numpy as np


def check(p):
    try:
        w = wave.open(p)
        sr = w.getframerate()
        n = w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float64) / 32768
    except Exception as e:
        return False, f"unreadable: {e}"
    dur = n / sr
    if dur < 0.5:
        return False, f"too short ({dur:.1f}s)"
    fl = int(0.025 * sr)
    m = len(x) // fl
    fr = x[:m * fl].reshape(m, fl)
    e = np.sqrt((fr ** 2).mean(1) + 1e-12)
    cv = e.std() / (e.mean() + 1e-9)                 # speech pulses; drones/noise don't
    silent = float((e < 1e-4).mean())
    clip = float((np.abs(x) > 0.999).mean())
    # voiced content: energy in the 80-400 Hz band vs total, in loud frames
    loud = fr[e > np.percentile(e, 70)]
    S = np.abs(np.fft.rfft(loud * np.hanning(fl), axis=1)).mean(0)
    fq = np.fft.rfftfreq(fl, 1 / sr)
    voiced = S[(fq > 80) & (fq < 400)].sum() / (S.sum() + 1e-12)
    # harmonicity in LOUD frames: real speech has harmonic stacks; a broken
    # decoder can pulse like speech but has none. Calibrated on human-labelled
    # files: real speech 3.4 / 4.1 vs broken 1.6.
    best = 0.0
    for f0 in range(120, 320, 8):
        h = S[[(np.abs(fq - f0 * k)).argmin() for k in (1, 2, 3)]].mean()
        o = S[[(np.abs(fq - (f0 * k + f0 / 2))).argmin() for k in (1, 2, 3)]].mean()
        best = max(best, float(h / (o + 1e-12)))
    ok = True
    why = []
    # 0.75 was set on calm narration with long pauses; a steady narrator without long pauses scored 0.71 on real
    # speech (1 Dec 2026, a 10-step pilot; harmonics passed). The harmonic check is what separates broken decoders.
    cv_min = float(os.environ.get("NGATE_CV_MIN", "0.75"))
    if cv < cv_min:
        ok = False; why.append(f"weak speech dynamics (cv {cv:.2f} < {cv_min})")
    if best < 2.0:
        ok = False; why.append(f"no harmonic structure ({best:.1f}x)")
    if silent > 0.85:
        ok = False; why.append(f"mostly silent ({silent * 100:.0f}%)")
    if clip > 0.02:
        ok = False; why.append(f"clipping ({clip * 100:.1f}%)")
    if voiced < 0.15:
        ok = False; why.append(f"no voiced energy ({voiced:.2f})")
    return ok, (", ".join(why) if why else f"cv {cv:.2f} harm {best:.1f}x dur {dur:.0f}s")


if __name__ == "__main__":
    bad = 0
    for f in sys.argv[1:]:
        ok, msg = check(f)
        print(f"  NGATE {f.split('/')[-1]:34} {'ok  ' if ok else 'FAIL'} {msg}")
        bad += 0 if ok else 1
    print(f"NGATE_RESULT fail={bad}/{len(sys.argv) - 1}")
    sys.exit(1 if bad else 0)
