#!/usr/bin/env python3
"""INTELLIGIBILITY GATE: a machine listener reads the words back.

Neither the drone check ("is it speech?") nor the voice gate ("is it the same
voice?") can tell whether the words are actually there. Whisper transcribes
each render; we compare it with the intended text (word error rate) and also
report Whisper's own confidence. Gate real corpus clips too, to calibrate
what a good WER looks like for your voice and language.

Note: intelligibility is not acceptability. This gate passed a set of renders
at WER 0.00 that a listener rejected outright as unnatural.

Usage: asr_gate.py [--language en] [--model small] <text-or-@file> <wav> [<text-or-@file> <wav> ...]
Pass: WER <= 0.20 and mean segment log-probability > -0.8.
"""
import argparse
import re
import unicodedata

from faster_whisper import WhisperModel


def norm(s):
    s = unicodedata.normalize("NFKD", s.lower().replace("ß", "ss"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return [w for w in re.split(r"[^a-z0-9]+", s) if w]


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r)][len(h)] / max(len(r), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", default="en")
    ap.add_argument("--model", default="small", help="faster-whisper size; large-v3 for final QA")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("pairs", nargs="+")
    a = ap.parse_args()
    model = WhisperModel(a.model, device=a.device, compute_type="int8" if a.device == "cpu" else "float16")
    pairs = [(a.pairs[i], a.pairs[i + 1]) for i in range(0, len(a.pairs) - 1, 2)]
    print(f"{'file':<28}{'WER':>7}{'conf':>7}  transcript")
    fails = 0
    for text, wav in pairs:
        if text.startswith("@"):
            text = open(text[1:]).read().strip()
        segs, _ = model.transcribe(wav, language=a.language, beam_size=5)
        segs = list(segs)
        hyp = " ".join(s.text for s in segs).strip()
        conf = sum(s.avg_logprob for s in segs) / max(len(segs), 1) if segs else -9.0
        w = wer(text, hyp)
        ok = w <= 0.20 and conf > -0.8
        fails += not ok
        print(f"{wav.split('/')[-1]:<28}{w:>7.2f}{conf:>7.2f}  {hyp[:64]}  {'PASS' if ok else 'FAIL'}")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
