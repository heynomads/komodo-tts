#!/usr/bin/env python3
"""Build a kikiri-format filelist from LibriTTS-R (CC-BY-4.0).

Scans <split>/**/*.wav with the matching .normalized.txt, keeps 1.8-16 s clips
with >= 3 words, phonemizes with misaki (espeak fallback for unknown words),
and writes `relative/path.wav|IPA|speaker_int` lines (speaker ids remapped to
0..N). The universal head was trained on the dev-clean split.

LibriTTS-R: https://www.openslr.org/141/  (attribution required — see NOTICE)

Usage:
    python vocoder_head/prep_libritts.py --root /data/LibriTTS_R/dev-clean \
        --out /data/libritts_filelist.txt
"""
import argparse
from pathlib import Path

import soundfile as sf
from misaki import en, espeak

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="a LibriTTS-R split folder, e.g. .../dev-clean")
ap.add_argument("--out", required=True)
ap.add_argument("--min-sec", type=float, default=1.8)
ap.add_argument("--max-sec", type=float, default=16.0)
a = ap.parse_args()

ROOT = Path(a.root)
g2p = en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False))

spk_map = {}
rows, skipped = 0, 0
with open(a.out, "w", encoding="utf-8") as f:
    for wav in sorted(ROOT.rglob("*.wav")):
        txt_file = wav.with_suffix(".normalized.txt")
        if not txt_file.exists():
            skipped += 1
            continue
        try:
            info = sf.info(str(wav))
            dur = info.frames / info.samplerate
        except Exception:
            skipped += 1
            continue
        if not (a.min_sec <= dur <= a.max_sec):
            skipped += 1
            continue
        text = txt_file.read_text(encoding="utf-8").strip()
        if len(text.split()) < 3:
            skipped += 1
            continue
        try:
            ipa, _ = g2p(text)
        except Exception:
            skipped += 1
            continue
        if not ipa or len(ipa) < 10:
            skipped += 1
            continue
        spk = wav.parts[-3]                          # LibriTTS layout: spk/chapter/file.wav
        sid = spk_map.setdefault(spk, len(spk_map))
        f.write(f"{wav.relative_to(ROOT)}|{ipa}|{sid}\n")
        rows += 1
        if rows % 500 == 0:
            print(f"  {rows} rows...", flush=True)

print(f"FILELIST_DONE rows={rows} skipped={skipped} speakers={len(spk_map)} -> {a.out}")
