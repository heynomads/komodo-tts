#!/usr/bin/env python3
"""CORPUS TRIAL: screen every clip for music and for a foreign/absent voice.

This was the single highest-value step in our real-voice recipe. A batch we
had been told was "music-free" turned out to contain music in ~20% of clips,
and 124 clips were PURE MUSIC with transcripts Whisper had hallucinated — the
model learned text -> music. Symptoms in the clone: a constant distant hum
and the voice character shifting between sentences. Purging the flagged
clips (about a fifth of that corpus †) and retraining removed both.

Flags (our thresholds):
  music      PANNs CNN14 "Music" probability > 0.3
  purity     resemblyzer cosine similarity to the corpus speaker centroid < 0.75
             (catches other speakers, and music-only clips that carry no voice)

It only FLAGS. Listen to 8-12 flagged clips (and a few of the clean ones)
before deleting anything, and ear-check a gate's rejects whenever you point
it at a new kind of source. Then pass --apply to quarantine the flagged clips.

Written for this release from our documented procedure (the original script
used the same two models and thresholds); not yet re-run in this form.
Needs: pip install panns-inference resemblyzer librosa soundfile

Input: either a folder with metadata.jsonl ({"file", "text"} rows, from
tools/cut_and_transcribe.py) or the default-track layout from
training/official_corpus.py (metadata.json + originals/).

Usage:
    python tools/corpus_trial.py <corpus_dir> [--report trial.tsv] [--apply]
(† = measured on our internal voices; see README.)
"""
import argparse
import json
import os
import shutil

import librosa
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--report", default="")
    ap.add_argument("--music-thr", type=float, default=0.3)
    ap.add_argument("--sim-thr", type=float, default=0.75)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--apply", action="store_true", help="move flagged clips to quarantine/ and rewrite metadata")
    a = ap.parse_args()

    from panns_inference import AudioTagging, labels
    from resemblyzer import VoiceEncoder, preprocess_wav

    official = os.path.exists(os.path.join(a.corpus, "metadata.json"))
    if official:  # default-track layout: metadata.json = [{"clip", "text"}], clips in originals/
        meta_path = os.path.join(a.corpus, "metadata.json")
        rows = [dict(r, file=os.path.join("originals", r["clip"])) for r in json.load(open(meta_path))]
    else:
        meta_path = os.path.join(a.corpus, "metadata.jsonl")
        rows = [json.loads(l) for l in open(meta_path) if l.strip()]
    files = [r["file"] for r in rows if r.get("file")]
    tagger = AudioTagging(checkpoint_path=None, device=a.device)
    music_idx = labels.index("Music")
    enc = VoiceEncoder(device=a.device)

    music, embs = {}, {}
    for f in files:
        p = os.path.join(a.corpus, f)
        y32, _ = librosa.load(p, sr=32000, mono=True)               # PANNs runs at 32 kHz
        clipwise, _ = tagger.inference(y32[None, :])
        music[f] = float(clipwise[0, music_idx])
        embs[f] = enc.embed_utterance(preprocess_wav(p))
    centroid = np.mean(np.stack(list(embs.values())), axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-9
    sim = {f: float(np.dot(e, centroid) / (np.linalg.norm(e) + 1e-9)) for f, e in embs.items()}

    flagged = {f for f in files if music[f] > a.music_thr or sim[f] < a.sim_thr}
    print(f"TRIAL {a.corpus}: {len(flagged)}/{len(files)} flagged "
          f"(music>{a.music_thr}: {sum(music[f] > a.music_thr for f in files)}, "
          f"purity<{a.sim_thr}: {sum(sim[f] < a.sim_thr for f in files)})")
    if a.report:
        with open(a.report, "w") as fh:
            fh.write("file\tmusic\tspeaker_sim\tflagged\n")
            for f in sorted(files, key=lambda x: (x not in flagged, sim[x])):
                fh.write(f"{f}\t{music[f]:.3f}\t{sim[f]:.3f}\t{int(f in flagged)}\n")
        print(f"report -> {a.report} (flagged first) — listen before you --apply")
    if a.apply and flagged:
        q = os.path.join(a.corpus, "quarantine")
        os.makedirs(q, exist_ok=True)
        for f in flagged:
            shutil.move(os.path.join(a.corpus, f), os.path.join(q, os.path.basename(f)))
        if official:
            json.dump([{k: v for k, v in r.items() if k != "file"} for r in rows if r["file"] not in flagged],
                      open(meta_path, "w"))
        else:
            with open(meta_path, "w") as fh:
                for r in rows:
                    if r.get("file") not in flagged:
                        fh.write(json.dumps(r) + "\n")
        print(f"quarantined {len(flagged)} clips")


if __name__ == "__main__":
    main()
