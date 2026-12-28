#!/usr/bin/env python3
"""Cut long single-speaker recordings into 2-14 s clips and transcribe them.

  1. load each recording, mono, 24 kHz (ffmpeg handles wav/flac/mp3/m4a)
  2. split at silences (librosa, top_db), then MERGE neighbouring speech
     intervals separated by less than --merge-gap seconds. Default 0.35 s;
     use ~0.70 s for a speaker who pauses INSIDE sentences — at the default
     gap the cutter split one speaker's words before their final consonant,
     the fragment was dropped as too short, and the trained voice learned to
     swallow word endings. Derive the gap from your speaker's own pauses.
  3. keep 2-14 s chunks, pad 100 ms each side, drop near-silent chunks
  4. transcribe with faster-whisper large-v3; drop text < 8 chars and chunks
     whose mean segment log-probability is below --min-logprob (-0.9).
     Do NOT tighten to -0.7 for slow or expressive speech: the strict setting
     silently deletes stretched, slow words — often exactly the register you
     want the voice to learn.
  5. write clips + metadata.jsonl ({"file", "text"} kept; {"text","rejected"}
     for low-confidence chunks — training/prep_corpus.py reuses those texts
     as out-of-distribution prompts)

Run the gates on the result BEFORE training: gates/snr_gate.py on the source,
a music/speaker-purity screen and an ear check of a random sample (see
docs/CLONE_A_VOICE.md).

Usage:
    python tools/cut_and_transcribe.py --src /data/raw_recordings --out /data/myvoice_corpus \
        [--language en] [--merge-gap 0.35] [--top-db 32] [--min-logprob -0.9] [--device cuda]
"""
import argparse
import glob
import json
import os
import subprocess
import tempfile

import librosa
import numpy as np
import soundfile as sf

SR = 24000


def load_any(path):
    with tempfile.NamedTemporaryFile(suffix=".wav") as t:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-ar", str(SR), "-ac", "1", t.name], check=True)
        y, _ = sf.read(t.name, dtype="float32")
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder of long recordings")
    ap.add_argument("--out", required=True)
    ap.add_argument("--language", default="en")
    ap.add_argument("--top-db", type=float, default=32.0)
    ap.add_argument("--merge-gap", type=float, default=0.35)
    ap.add_argument("--min-sec", type=float, default=2.0)
    ap.add_argument("--max-sec", type=float, default=14.0)
    ap.add_argument("--min-logprob", type=float, default=-0.9)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    srcs = sorted(p for ext in ("wav", "flac", "mp3", "m4a", "ogg")
                  for p in glob.glob(os.path.join(a.src, f"*.{ext}")))
    clips = []
    for i, path in enumerate(srcs):
        y = load_any(path)
        iv = librosa.effects.split(y, top_db=a.top_db, frame_length=2048, hop_length=512)
        merged = []
        for s, e in iv:
            if merged and s - merged[-1][1] < int(a.merge_gap * SR) and (e - merged[-1][0]) < int(a.max_sec * SR):
                merged[-1][1] = e
            else:
                merged.append([s, e])
        for j, (s, e) in enumerate(merged):
            if (e - s) < int(a.min_sec * SR) or (e - s) > int(a.max_sec * SR):
                continue
            pad = int(0.10 * SR)
            seg = y[max(0, s - pad):min(len(y), e + pad)]
            if np.sqrt((seg ** 2).mean()) < 0.006:
                continue
            clips.append((f"clip_{i:03d}_{j:04d}.wav", seg))
    print(f"[cut] {len(srcs)} recordings -> {len(clips)} candidate clips", flush=True)

    from faster_whisper import WhisperModel
    wm = WhisperModel("large-v3", device=a.device, compute_type="float16" if a.device == "cuda" else "int8")
    kept, total = 0, 0.0
    with open(os.path.join(a.out, "metadata.jsonl"), "w") as meta:
        for name, seg in clips:
            p = os.path.join(a.out, name)
            sf.write(p, seg, SR, subtype="PCM_16")
            segs, _ = wm.transcribe(p, language=a.language, beam_size=2, vad_filter=False)
            segs = list(segs)
            text = " ".join(s.text.strip() for s in segs).strip()
            lp = float(np.mean([s.avg_logprob for s in segs])) if segs else -9.0
            if len(text) < 8 or lp < a.min_logprob:
                os.remove(p)
                if text:
                    meta.write(json.dumps({"text": text, "rejected": True, "logprob": round(lp, 3)}) + "\n")
                continue
            meta.write(json.dumps({"file": name, "text": text, "logprob": round(lp, 3)}) + "\n")
            kept += 1
            total += len(seg) / SR
            if kept % 200 == 0:
                print(f"  kept {kept} ({total / 3600:.2f} h)", flush=True)
    print(f"CUT_TRANSCRIBE_DONE kept={kept} hours={total / 3600:.2f} -> {a.out}/metadata.jsonl", flush=True)


if __name__ == "__main__":
    main()
