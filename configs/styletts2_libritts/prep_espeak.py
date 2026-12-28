#!/usr/bin/env python3
"""Default track prep: corpus -> official-StyleTTS2 training lists, espeak front end.

The official LibriTTS weights were trained on espeak phonemes (en-us, with
punctuation and stress). Use the SAME front end for prep and rendering; a
render-time dialect mismatch produces garbage. Never mix misaki (Kokoro's G2P)
into this track.

Input, either:
  --metadata-json + --clips   the layout written by training/official_corpus.py
                              (metadata.json = [{"clip", "text"[, "spk"]}], clips in one folder)
  --corpus                    a folder with metadata.jsonl ({"file", "text"} rows, as
                              written by tools/cut_and_transcribe.py)

Logic (identical to our certified prep): clips shorter than 1.0 s are skipped;
texts are phonemized in one batch with espeak (language from --lang or
ESPEAK_LANG, default en-us; preserve_punctuation, with_stress); lines with more
than 2 % symbols outside the official TextCleaner table are dropped; the rest
are shuffled with seed 0; the first 20 lines are validation. The corpus must
yield MORE than --min-rows usable lines (default 400: in our fleet every run
that succeeded had 618-962 usable lines and every failure 264-373 †). OOD texts
are copied from the official repo's Data/OOD_texts.txt.

Writes <out>/wavs/, <out>/train_list.txt, <out>/val_list.txt, <out>/OOD_texts.txt
and prints PREP_OK train=N val=20 dropped=M.

Usage:
    ST2_DIR=~/StyleTTS2 python configs/styletts2_libritts/prep_espeak.py \\
        --metadata-json work/metadata.json --clips work/originals --out tr
    ST2_DIR=~/StyleTTS2 python configs/styletts2_libritts/prep_espeak.py \\
        --corpus /data/myvoice_corpus --out tr
(† = a number measured on our internal voices; see README.)
"""
import argparse
import json
import os
import random
import shutil
import sys

import phonemizer
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--metadata-json", help="metadata.json from training/official_corpus.py")
ap.add_argument("--clips", help="folder with the clips named in --metadata-json")
ap.add_argument("--corpus", help="folder with metadata.jsonl (tools/cut_and_transcribe.py)")
ap.add_argument("--out", required=True)
ap.add_argument("--lang", default=os.environ.get("ESPEAK_LANG", "en-us"))
ap.add_argument("--min-rows", type=int, default=400,
                help="refuse corpora with this many usable lines or fewer")
a = ap.parse_args()

ST2 = os.path.expanduser(os.environ.get("ST2_DIR", "~/StyleTTS2"))
sys.path.insert(0, ST2)
from text_utils import TextCleaner  # noqa: E402

if a.metadata_json:
    assert a.clips, "--metadata-json needs --clips"
    src_dir = a.clips
    rows = [(r["clip"], r["text"], r.get("spk", 0)) for r in json.load(open(a.metadata_json))]
elif a.corpus:
    src_dir = a.corpus
    rows = [json.loads(l) for l in open(os.path.join(a.corpus, "metadata.jsonl")) if l.strip()]
    rows = [(r["file"], r["text"], r.get("spk", 0)) for r in rows if r.get("file")]
else:
    ap.error("give --metadata-json + --clips, or --corpus")

tc = TextCleaner()
be = phonemizer.backend.EspeakBackend(language=a.lang, preserve_punctuation=True, with_stress=True)
T = a.out
W = os.path.join(T, "wavs")
os.makedirs(W, exist_ok=True)

texts, names = [], []
for name, text, spk in rows:
    p = os.path.join(src_dir, name)
    if not os.path.exists(p):
        continue
    if sf.info(p).duration < 1.0:
        continue
    texts.append(text.strip())
    names.append((name, spk))
ph = be.phonemize(texts)
lines, dropped = [], 0
for (name, spk), t, p in zip(names, texts, ph):
    p = p.strip()
    if not p:
        dropped += 1
        continue
    unk = sum(1 for c in p if c not in tc.word_index_dictionary and c != " ")
    if unk / max(len(p), 1) > 0.02:
        dropped += 1
        continue
    shutil.copy(os.path.join(src_dir, name), os.path.join(W, os.path.basename(name)))
    lines.append(f"{os.path.basename(name)}|{p}|{spk}")
random.seed(0)
random.shuffle(lines)
assert len(lines) > a.min_rows, f"too few usable lines ({len(lines)}); dropped={dropped}"
val, train = lines[:20], lines[20:]
open(os.path.join(T, "train_list.txt"), "w").write("\n".join(train) + "\n")
open(os.path.join(T, "val_list.txt"), "w").write("\n".join(val) + "\n")
ood = os.path.join(ST2, "Data", "OOD_texts.txt")
assert os.path.exists(ood), "official OOD_texts.txt missing"
shutil.copy(ood, os.path.join(T, "OOD_texts.txt"))
print(f"PREP_OK train={len(train)} val={len(val)} dropped={dropped}")
