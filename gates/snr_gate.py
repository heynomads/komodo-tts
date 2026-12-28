#!/usr/bin/env python3
"""SNR GATE: screen a source corpus for background noise BEFORE renting a GPU.

Finding (docs/FINDINGS.md, "The buzz"): on 10 clones made with one frozen
recipe on the default track, the source recordings' signal-to-noise ratio
separated the clones a listener heard buzzing from the clean ones with no
overlap — buzzing 29.1-43.9 dB, clean 47.7-69.5 dB † — so we gate at 46 dB.
What we know of the mechanism: the model learns its training diet's noise
floor as part of the voice and synthesises it, most audibly in silences and
sentence ends. (An earlier explanation, that a tiny predicted pitch switches
the decoder's sine source on in silent frames, was tested and RETRACTED: those
frames are already unvoiced at run time, and forcing them unvoiced changed the
render by 0.00 %.) No render-time switch removes it; clean sources do.

Measure: per clip, frame energy in dB (20 ms frames, 10 ms hop);
noise floor = 10th percentile of frame energy; speech level = 90th
percentile; SNR = speech - floor. Corpus verdict = median over clips.
Run it on the ORIGINAL recordings, before any denoising.

IMPORTANT — this is a re-implementation from our written method, not the
script the 46 dB threshold was calibrated with (that one did not survive in
our archive). Treat 46 dB as a starting point: run --calibrate on a few clips
you KNOW are clean and a few you know are noisy and check the split before you
trust the threshold. A PASS means "worth renting a box for", never "this will
be clean". It screens for background noise only; it says nothing about the
separate "mechanical layer" defect.

(† = measured on our internal voices; see README.)

Usage:
  python gates/snr_gate.py /path/to/clips [--threshold 46] [--max-clips 300]
  python gates/snr_gate.py --calibrate good_dir noisy_dir
Exit 1 if the corpus median is below the threshold.
"""
import argparse
import glob
import os
import random
import sys

import numpy as np
import soundfile as sf


def clip_snr(path, frame_ms=20.0, hop_ms=10.0):
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    fl, hop = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    if len(y) < fl * 10:
        return None
    n = 1 + (len(y) - fl) // hop
    idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
    e = 10 * np.log10(np.mean(y[idx] ** 2, axis=1) + 1e-12)
    floor = np.percentile(e, 10)
    speech = np.percentile(e, 90)
    return float(speech - floor)


def corpus_snr(folder, max_clips, seed=0):
    files = sorted(glob.glob(os.path.join(folder, "**", "*.wav"), recursive=True)
                   + glob.glob(os.path.join(folder, "**", "*.flac"), recursive=True))
    random.Random(seed).shuffle(files)
    vals = [v for v in (clip_snr(f) for f in files[:max_clips]) if v is not None]
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--threshold", type=float, default=46.0)
    ap.add_argument("--max-clips", type=int, default=300)
    ap.add_argument("--calibrate", nargs=2, metavar=("GOOD_DIR", "NOISY_DIR"))
    a = ap.parse_args()

    if a.calibrate:
        for label, d in zip(("known-clean", "known-noisy"), a.calibrate):
            v = corpus_snr(d, a.max_clips)
            print(f"{label:12} n={len(v):4d} median={np.median(v):5.1f} dB  "
                  f"p10={np.percentile(v, 10):5.1f}  p90={np.percentile(v, 90):5.1f}")
        print(f"threshold under test: {a.threshold} dB — it should sit between the two medians")
        return 0

    if not a.folder:
        ap.error("give a corpus folder or --calibrate GOOD NOISY")
    v = corpus_snr(a.folder, a.max_clips)
    if not v:
        print("SNR_GATE ERROR: no usable clips")
        return 1
    med = float(np.median(v))
    ok = med >= a.threshold
    print(f"SNR_GATE {a.folder}: n={len(v)} median={med:.1f} dB "
          f"(p10 {np.percentile(v, 10):.1f}, p90 {np.percentile(v, 90):.1f})  "
          f"threshold {a.threshold:.0f} dB  -> {'PASS' if ok else 'FAIL (expect buzz in silences)'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
