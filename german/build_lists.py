#!/usr/bin/env python3
"""Turn german/prep_hui.py output into multi-speaker training lists.

  - speaker names -> integer ids (sorted, stable)
  - shuffle, hold out max(100, 2%) for validation
  - OOD texts: 500 random training phoneme strings (already phonemized)
  - links the audio folder and the converted Kokoro base into the train dir

Usage:
    python german/build_lists.py --hui /data/hui_de --train-dir /data/de_base \
        --kokoro-base /data/de_base/kokoro_base.pth [--balanced-subset 6100]
then see docs/GERMAN.md for the stage-1 / stage-2 commands.
"""
import argparse
import json
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--hui", required=True, help="output folder of german/prep_hui.py")
ap.add_argument("--train-dir", required=True)
ap.add_argument("--kokoro-base", default="", help="kokoro_base.pth to link in (optional)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--balanced-subset", type=int, default=0,
                help="also write train_list_balanced.txt with ~N lines, equal per speaker (stage 2)")
a = ap.parse_args()

random.seed(a.seed)
os.makedirs(a.train_dir, exist_ok=True)
wavs = os.path.join(a.train_dir, "wavs")
if not os.path.exists(wavs):
    os.symlink(os.path.abspath(os.path.join(a.hui, "audio")), wavs)
if a.kokoro_base and not os.path.exists(os.path.join(a.train_dir, "kokoro_base.pth")):
    os.symlink(os.path.abspath(a.kokoro_base), os.path.join(a.train_dir, "kokoro_base.pth"))

lines = [l.strip() for l in open(os.path.join(a.hui, "all_list.txt")) if l.strip() and l.count("|") == 2]
speakers = sorted(set(l.split("|")[2] for l in lines))
spk2id = {s: i for i, s in enumerate(speakers)}
entries = []
for l in lines:
    p, ph, spk = l.split("|")
    entries.append(f"{p.split('/', 1)[-1]}|{ph}|{spk2id[spk]}")    # path relative to wavs/
random.shuffle(entries)
nval = max(100, len(entries) // 50)
val, train = entries[:nval], entries[nval:]
open(os.path.join(a.train_dir, "train_list.txt"), "w").write("\n".join(train) + "\n")
open(os.path.join(a.train_dir, "val_list.txt"), "w").write("\n".join(val) + "\n")
ood = [e.split("|")[1] for e in random.sample(entries, min(500, len(entries)))]
open(os.path.join(a.train_dir, "OOD_texts.txt"), "w").write("\n".join(ood) + "\n")
json.dump(spk2id, open(os.path.join(a.train_dir, "speakers.json"), "w"), indent=1)
print(f"DONE train={len(train)} val={len(val)} ood={len(ood)} speakers={len(speakers)}")

if a.balanced_subset:
    # Stage 2 of the released base ("take 4") trained on a ~6.1k-clip subset
    # balanced across speakers to fit the budget. We did not keep that exact
    # list; this draws an equal share per speaker, capped by what each has.
    by_spk = {}
    for e in train:
        by_spk.setdefault(e.split("|")[2], []).append(e)
    share = a.balanced_subset // max(len(by_spk), 1)
    sub = [e for rows in by_spk.values() for e in random.sample(rows, min(share, len(rows)))]
    random.shuffle(sub)
    open(os.path.join(a.train_dir, "train_list_balanced.txt"), "w").write("\n".join(sub) + "\n")
    print(f"balanced subset: {len(sub)} lines ({share}/speaker) -> train_list_balanced.txt")
