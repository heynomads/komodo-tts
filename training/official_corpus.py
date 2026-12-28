#!/usr/bin/env python3
"""Build a training corpus in the layout the default (official StyleTTS2) track uses:

    <out>/originals/<prefix>_00000.wav ...   24 kHz mono PCM16 clips
    <out>/metadata.json                       [{"clip": "<prefix>_00000.wav", "text": "..."}, ...]

Every clip name starts with <prefix>_ and the script refuses to finish if one
does not (a provenance fence: the renderer only takes reference clips with that
prefix, so a stray clip from another voice can never become a style reference).

Three sources:

  raw      long recordings of ONE speaker, no transcripts. Reproduces our
           certified pipeline exactly:
             - load at 24 kHz mono; 20 ms frames (480 samples); a frame is
               silent if its RMS < max(3 x the 5th-percentile frame RMS, 1e-4)
             - a boundary is placed after 28 consecutive silent frames (560 ms)
             - segments shorter than 2.5 s are dropped; segments longer than
               11.5 s are cut into 8 s pieces (hard cuts, which can split a
               word; the remainder is kept if >= 2.5 s)
             - transcribe every clip with faster-whisper large-v3 (fp16 on
               GPU); keep it only if the text has >= 3 words, else delete it
  hifitts  one reader of NVIDIA's Hi-Fi TTS (OpenSLR 109, CC BY 4.0) with its
           official transcripts (no ASR). Reproduces the demo-voice prep:
           books by total duration (longest first), clips 2.5-11.5 s, shuffled
           with seed 42, resampled to 24 kHz, clips peaking >= 0.999 (clipped)
           or < 0.05 (near-silent) skipped, until --minutes is reached
  jsonl    a corpus already cut by tools/cut_and_transcribe.py
           (metadata.jsonl rows {"file", "text"}); clips outside
           --min-s/--max-s (default 2.5-11.5 s, the certified range) are skipped

Gates (exit 1 when a gate fails): --min-files source files (raw), --min-minutes
of clips, --min-rows transcribed clips (default 500, the certified default).

Usage:
    python training/official_corpus.py raw --src /data/recordings --out /work/work --prefix myvoice
    python training/official_corpus.py hifitts --root /data/hi_fi_tts_v0 --reader 6097 \\
        --minutes 150 --out /work/work --prefix komodo
    python training/official_corpus.py jsonl --corpus /data/myvoice_corpus --out /work/work --prefix myvoice

Then screen it (gates/snr_gate.py on the SOURCE audio, tools/corpus_trial.py on
<out>) and train with training/train_official.sh --prepared.
"""
import argparse
import collections
import glob
import json
import os
import random
import re
import shutil
import sys

import numpy as np
import soundfile as sf

SR = 24000


def fail(msg):
    print(msg, flush=True)
    sys.exit(1)


def fresh_out(out):
    # stale-clip fence: a fresh build always starts from an empty folder, so
    # clips from an earlier or partial build can never merge into this one
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "originals"))


def split_raw(a):
    import librosa
    files = sorted(sum([glob.glob(os.path.join(a.src, "**", f"*.{e}"), recursive=True)
                        for e in ("mp3", "wav", "flac", "m4a")], []))
    if len(files) < a.min_files:
        fail(f"SPLIT_FAIL only {len(files)} source files (gate: >= {a.min_files})")
    fresh_out(a.out)
    O = os.path.join(a.out, "originals")
    n, total = 0, 0.0
    for f in files:
        y, _ = librosa.load(f, sr=SR, mono=True)
        fr = y[:len(y) // 480 * 480].reshape(-1, 480)
        rms = np.sqrt((fr ** 2).mean(1))
        sil = rms < max(np.percentile(rms, 5) * 3, 1e-4)
        bounds, run = [0], 0
        for i2, s in enumerate(sil):
            run = run + 1 if s else 0
            if run == 28:
                bounds.append(i2 * 480)
        bounds.append(len(y))
        start = 0
        for b in bounds[1:]:
            seg = y[start:b]
            start = b
            d = len(seg) / SR
            if d < 2.5:
                continue
            while d > 11.5:
                piece = seg[:int(8 * SR)]
                seg = seg[int(8 * SR):]
                d = len(seg) / SR
                sf.write(os.path.join(O, f"{a.prefix}_{n:05d}.wav"), piece.astype(np.float32), SR, subtype="PCM_16")
                n += 1
                total += 8
            if len(seg) / SR >= 2.5:
                sf.write(os.path.join(O, f"{a.prefix}_{n:05d}.wav"), seg.astype(np.float32), SR, subtype="PCM_16")
                n += 1
                total += len(seg) / SR
    print(f"SPLIT_OK clips={n} minutes={total / 60:.1f}", flush=True)
    if total / 60 < a.min_minutes:
        fail(f"SPLIT_FAIL split too small ({total / 60:.1f} min, gate: >= {a.min_minutes})")

    from faster_whisper import WhisperModel
    m = WhisperModel(a.whisper_model, device=a.device,
                     compute_type="float16" if a.device == "cuda" else "int8")
    word = re.compile(r"[A-Za-z']+") if a.language == "en" else re.compile(r"[^\W\d_]+")
    rows = []
    clips = sorted(glob.glob(os.path.join(O, f"{a.prefix}_*.wav")))
    for i, f in enumerate(clips):
        segs, _ = m.transcribe(f, language=a.language)
        txt = " ".join(s.text for s in segs).strip()
        if len(word.findall(txt)) >= 3:
            rows.append({"clip": os.path.basename(f), "text": txt})
        else:
            os.remove(f)
        if (i + 1) % 400 == 0:
            print(f"  {i + 1}/{len(clips)}", flush=True)
    return rows


def _clip_snr(path):
    """The source-SNR measure of gates/snr_gate.py (recovered original, 23 Aug): 20 ms frames, speech = 90th
    percentile of frame level, floor = 10th percentile. On tightly cut sentence clips the 10th percentile still
    holds some speech, so the absolute value reads LOWER than on whole recordings: used here to RANK, not to gate."""
    try:
        y, sr = sf.read(path, dtype="float32")
    except Exception:
        return None
    y = y.mean(axis=1) if y.ndim > 1 else y
    h = int(0.02 * sr); n = len(y) // h
    if n < 50:
        return None
    e = np.sqrt((y[:n * h].reshape(n, h) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(e + 1e-9)
    return float(np.percentile(db, 90) - np.percentile(db, 10))


def _rank_quiet(a, by_book):
    """Handbook 5 Aug, step 3 ("for stricter targets ... train only on clips whose post-clean floor MEASURES quiet"),
    and the 46 dB source gate (Bible). Measures every 2.5-11.5 s clip of the reader in parallel, ranks BOOKS by
    their median clip SNR (one book = one room and microphone; the reference pool should stay inside one book so
    the voice does not shift, Bible L398), takes the quietest books first and, inside a book, its quietest clips
    first, drops clips below --min-clip-snr, and writes the whole table to <out>/../snr_select.tsv.
    (A room-tail ranking was tried on 2 Dec and dropped: the records' measure could not be reproduced, and the
    records warn against steering by unvalidated acoustic measures.)"""
    from concurrent.futures import ProcessPoolExecutor
    items = [(b, c) for b, cl in by_book.items() for c in cl if 2.5 <= c["duration"] <= 11.5]
    paths = [os.path.join(a.root, c["audio_filepath"]) for _, c in items]
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 8) as ex:
        snrs = list(ex.map(_clip_snr, paths, chunksize=64))
    per_book = collections.defaultdict(list)
    for (b, c), s in zip(items, snrs):
        if s is not None:
            c["_snr"] = s; per_book[b].append(c)
    stats = sorted(([b, float(np.median([c["_snr"] for c in cl])), sum(c["duration"] for c in cl) / 60, len(cl)]
                    for b, cl in per_book.items()), key=lambda r: -r[1])
    rep = os.path.join(os.path.dirname(os.path.abspath(a.out)), "snr_select.tsv")
    os.makedirs(os.path.dirname(rep), exist_ok=True)
    with open(rep, "w") as fh:
        fh.write("book\tmedian_clip_snr_db\tminutes\tclips\n")
        fh.writelines(f"{b}\t{m:.1f}\t{mi:.1f}\t{n}\n" for b, m, mi, n in stats)
    allv = [c["_snr"] for cl in per_book.values() for c in cl]
    print(f"SNR_RANK clips={len(allv)} median={np.median(allv):.1f} dB p90={np.percentile(allv, 90):.1f} "
          f">=46 dB: {sum(v >= 46 for v in allv)} clips | books best->worst (snr dB / minutes): "
          + " ".join(f"{b}:{m:.1f}/{mi:.0f}" for b, m, mi, _ in stats), flush=True)
    return [(b, sorted([c for c in per_book[b] if c["_snr"] >= a.min_clip_snr], key=lambda c: -c["_snr"]))
            for b, *_ in stats]


def from_hifitts(a):
    import soxr
    man = os.path.join(a.root, f"{a.reader}_manifest_{a.subset}_train.json")
    if not os.path.exists(man):
        fail(f"manifest not found: {man} (download Hi-Fi TTS from OpenSLR 109 first)")
    rows_in = [json.loads(l) for l in open(man) if l.strip()]
    by_book = collections.defaultdict(list)
    for r in rows_in:
        by_book[r["audio_filepath"].split("/")[-2]].append(r)
    if a.rank_quiet:
        books = _rank_quiet(a, by_book)          # quietest books first; inside a book, quietest clips first
    else:
        books = sorted(by_book.items(), key=lambda kv: -sum(x["duration"] for x in kv[1]))
    fresh_out(a.out)
    O = os.path.join(a.out, "originals")
    rows, total, n, used = [], 0.0, 0, []
    random.seed(42)
    for book, clips in books:
        if total >= a.minutes * 60:
            break
        used.append(book)
        clips = [c for c in clips if 2.5 <= c["duration"] <= 11.5]
        if not a.rank_quiet:
            random.shuffle(clips)
        for c in clips:
            if total >= a.minutes * 60:
                break
            p = os.path.join(a.root, c["audio_filepath"])
            if not os.path.exists(p):
                continue
            w, sr = sf.read(p, dtype="float32")
            w = w.mean(axis=1) if w.ndim > 1 else w
            w = soxr.resample(w, sr, SR)
            pk = float(np.abs(w).max())
            if pk >= 0.999 or pk < 0.05:
                continue
            name = f"{a.prefix}_{n:05d}.wav"
            sf.write(os.path.join(O, name), w, SR, subtype="PCM_16")
            rows.append({"clip": name, "text": (c.get("text_no_preprocessing") or c["text"]).strip(),
                         "source": c["audio_filepath"], **({"snr_db": round(c["_snr"], 1)} if "_snr" in c else {})})
            n += 1
            total += len(w) / SR
    print(f"SPLIT_OK clips={n} minutes={total / 60:.1f} books={len(used)}", flush=True)
    if total / 60 < a.min_minutes:
        fail(f"SPLIT_FAIL only {total / 60:.1f} min (gate: >= {a.min_minutes})")
    return rows


def from_jsonl(a):
    import librosa
    meta = os.path.join(a.corpus, "metadata.jsonl")
    rows_in = [json.loads(l) for l in open(meta) if l.strip()]
    rows_in = [r for r in rows_in if r.get("file") and r.get("text")]
    fresh_out(a.out)
    O = os.path.join(a.out, "originals")
    rows, total, n, skipped = [], 0.0, 0, 0
    for r in rows_in:
        p = os.path.join(a.corpus, r["file"])
        if not os.path.exists(p):
            continue
        y, _ = librosa.load(p, sr=SR, mono=True)
        d = len(y) / SR
        if not (a.min_s <= d <= a.max_s):
            skipped += 1
            continue
        name = f"{a.prefix}_{n:05d}.wav"
        sf.write(os.path.join(O, name), y.astype(np.float32), SR, subtype="PCM_16")
        rows.append({"clip": name, "text": r["text"].strip(), "source": r["file"]})
        n += 1
        total += d
    print(f"SPLIT_OK clips={n} minutes={total / 60:.1f} skipped_by_length={skipped}", flush=True)
    if total / 60 < a.min_minutes:
        fail(f"SPLIT_FAIL only {total / 60:.1f} min (gate: >= {a.min_minutes})")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", required=True, help="output folder (emptied first)")
    common.add_argument("--prefix", required=True, help="clip-name prefix = provenance tag, e.g. myvoice")
    common.add_argument("--min-minutes", type=float, default=60.0)
    common.add_argument("--min-rows", type=int, default=500)
    r = sub.add_parser("raw", parents=[common])
    r.add_argument("--src", required=True)
    r.add_argument("--min-files", type=int, default=1)
    r.add_argument("--language", default="en")
    r.add_argument("--whisper-model", default="large-v3")
    r.add_argument("--device", default="cuda")
    h = sub.add_parser("hifitts", parents=[common])
    h.add_argument("--root", required=True, help="the extracted hi_fi_tts_v0 folder")
    h.add_argument("--reader", required=True, help="reader id, e.g. 6097")
    h.add_argument("--subset", default="clean", choices=["clean", "other"])
    h.add_argument("--minutes", type=float, default=150.0)
    h.add_argument("--rank-quiet", action="store_true",
                   help="measure every clip's SNR; take the quietest books first and their quietest clips first")
    h.add_argument("--min-clip-snr", type=float, default=0.0, help="with --rank-quiet: drop clips below this SNR")
    j = sub.add_parser("jsonl", parents=[common])
    j.add_argument("--corpus", required=True)
    j.add_argument("--min-s", type=float, default=2.5)
    j.add_argument("--max-s", type=float, default=11.5)
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9]+", a.prefix):
        fail("--prefix must be letters and digits only")

    rows = {"raw": split_raw, "hifitts": from_hifitts, "jsonl": from_jsonl}[a.mode](a)
    json.dump(rows, open(os.path.join(a.out, "metadata.json"), "w"))
    if not all(x["clip"].startswith(a.prefix + "_") for x in rows):
        fail("PROVENANCE VIOLATION: a clip name does not carry the prefix")
    print(f"TRANS_OK kept={len(rows)} PROVENANCE=100% {a.prefix}_", flush=True)
    if len(rows) < a.min_rows:
        fail(f"CORPUS_TOO_SMALL {len(rows)} clips (gate: >= {a.min_rows})")
    print(f"corpus ready: {len(rows)} clips -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
