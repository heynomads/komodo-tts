#!/usr/bin/env python3
"""Build the balanced multi-speaker German training set from HUI-Audio-Corpus-German.

What we used for the Komodo German base (29.6 h, 11,286 clips, 13 speakers):
  - 3 of HUI's main speakers, capped at 90 min each
  - every speaker in HUI's "others" (clean) set with >= 45 min of data,
    capped at 150 min each, minus 2 speakers we excluded by ear (a regional
    accent and an archaic delivery that we did not want in a base model)
Balance-by-cap is a QUALITY choice, not a budget one: one dominant speaker
collapses the base's prosody toward that speaker.

Per clip: 2-30 s, >= 3 words, resampled to 24 kHz mono 16-bit (ffmpeg),
phonemized with espeak German through misaki's EspeakG2P. Kokoro's 178-symbol
table has no `ʏ`, so it is mapped to `y` (kikiri's guide documents the same).

Input: the HUI zip files, downloaded by you from the official source
(https://github.com/iisys-hof/HUI-Audio-Corpus-German). Each zip has
per-speaker folders of wavs plus metadata.csv files (id|text).

Usage:
    python german/prep_hui.py --out /data/hui_de \
        --main SPEAKER_A=/dl/speaker_a.zip --main SPEAKER_B=/dl/speaker_b.zip ... \
        --others-zip /dl/others_clean.zip [--exclude NAME ...]
Output: <out>/audio/*.wav and <out>/all_list.txt  (audio/<file>.wav|IPA|<speaker>)
Re-runnable: clips already written are counted, not re-converted.
"""
import argparse
import io
import os
import random
import subprocess
import tempfile
import zipfile
from collections import defaultdict

import soundfile as sf
from misaki import espeak

OOV = {"ʏ": "y"}  # not in Kokoro's symbol table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--main", action="append", default=[], help="NAME=path/to/zip (repeatable)")
    ap.add_argument("--others-zip", default="")
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--main-cap", type=float, default=90.0, help="minutes per main speaker")
    ap.add_argument("--other-cap", type=float, default=150.0, help="minutes per accepted other speaker")
    ap.add_argument("--min-other", type=float, default=45.0, help="min minutes an 'other' speaker must have")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()

    random.seed(a.seed)
    g2p = espeak.EspeakG2P(language="de")
    audio = os.path.join(a.out, "audio")
    os.makedirs(audio, exist_ok=True)
    list_path = os.path.join(a.out, "all_list.txt")
    lines = []
    tmp_in = os.path.join(tempfile.gettempdir(), "_hui_in.wav")

    def phon(t):
        p = g2p(t)
        p = str(p[0] if isinstance(p, tuple) else p)
        for k, v in OOV.items():
            p = p.replace(k, v)
        return p

    def resample(raw, out):
        open(tmp_in, "wb").write(raw)
        subprocess.run(["ffmpeg", "-y", "-i", tmp_in, "-ar", "24000", "-ac", "1", "-sample_fmt", "s16", out],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    def transcripts(zf):
        tr = {}
        for n in zf.namelist():
            if n.endswith("metadata.csv"):
                for row in zf.read(n).decode("utf-8", "ignore").splitlines():
                    if "|" in row:
                        cid, txt = row.split("|", 1)
                        tr[cid.strip()] = txt.strip()
        return tr

    def take(zf, wavs, tr, speaker, cap_min):
        random.shuffle(wavs)
        total, n_ok = 0.0, 0
        for w in wavs:
            cid = os.path.basename(w)[:-4]
            txt = tr.get(cid)
            if not txt or len(txt.split()) < 3:
                continue
            outp = os.path.join(audio, f"{speaker}_{cid}.wav")
            try:
                if os.path.exists(outp):
                    dur = sf.info(outp).duration
                else:
                    data = zf.read(w)
                    dur = sf.info(io.BytesIO(data)).duration
                    if dur < 2 or dur > 30:
                        continue
                    resample(data, outp)
                lines.append(f"audio/{speaker}_{cid}.wav|{phon(txt)}|{speaker}")
                total += dur
                n_ok += 1
                if total >= cap_min * 60:
                    break
            except Exception:
                continue
        print(f"  {speaker}: {n_ok} clips, {total / 60:.1f} min", flush=True)

    for spec in a.main:
        name, path = spec.split("=", 1)
        print(f"[main] {name}", flush=True)
        with zipfile.ZipFile(path) as zf:
            take(zf, [n for n in zf.namelist() if n.lower().endswith(".wav")], transcripts(zf), name, a.main_cap)

    if a.others_zip:
        with zipfile.ZipFile(a.others_zip) as zf:
            tr = transcripts(zf)
            spk_wavs = defaultdict(list)
            for n in zf.namelist():
                if n.lower().endswith(".wav"):
                    spk_wavs[n.split("/")[0]].append(n)
            # ~5 s average clip length -> rough minutes available per speaker
            accepted = {s: w for s, w in spk_wavs.items()
                        if len(w) * 5 / 60 >= a.min_other and s not in set(a.exclude)}
            print(f"[others] {len(spk_wavs)} speakers, {len(accepted)} accepted (>= {a.min_other:.0f} min, "
                  f"{len(a.exclude)} excluded)", flush=True)
            for sp in sorted(accepted):
                take(zf, accepted[sp], tr, sp, a.other_cap)

    with open(list_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    spk = sorted(set(l.split("|")[-1] for l in lines))
    print(f"DONE: {len(lines)} clips across {len(spk)} speakers -> {list_path}", flush=True)


if __name__ == "__main__":
    main()
