#!/usr/bin/env python3
"""Ground truth for the pitch numbers: build 6 ~20-s 'texts' from the real reader's held-out-ish clips
(every 40th corpus clip, consecutive groups, 0.45-s gaps like the renders) into <out>/rend_real/gN/session.wav.
usage: real_reader_groups.py <metadata.json> <clips dir> <out root>"""
import json, os, sys
import numpy as np, soundfile as sf, librosa

rows = json.load(open(sys.argv[1])); clips, out = sys.argv[2], sys.argv[3]
pick = rows[::40]
g, buf, dur = 0, [], 0.0
for r in pick:
    y, sr = sf.read(os.path.join(clips, r["clip"]), dtype="float32")
    if sr != 24000: y = librosa.resample(y, orig_sr=sr, target_sr=24000)
    buf += [y, np.zeros(int(0.45 * 24000), dtype=np.float32)]; dur += len(y) / 24000
    if dur >= 20:
        d = os.path.join(out, "rend_real", f"g{g}"); os.makedirs(d, exist_ok=True)
        sf.write(os.path.join(d, "session.wav"), np.concatenate(buf), 24000)
        g, buf, dur = g + 1, [], 0.0
        if g == 6: break
print("real groups", g)
