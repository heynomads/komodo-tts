#!/usr/bin/env python3
"""Quarantine corpus clips that contain voice-dropout "slips" (gates/slip_detect.py).

Moves flagged clips to <corpus>/quarantine/ and rewrites metadata.jsonl.
--count-only just reports. Use on SYNTHETIC corpora; on one real human voice
the detector false-rejected 46% of clips †, so ear-check its rejects first.

Background: in one synthetic corpus 30-49% of clips carried micro voice-breaks;
the trained clone inherited them and a vocoder fine-tune amplified them at
specific words (2 events raw -> 5-9 events after †). Fix at the source.
(† = measured on our internal voices; see README.)

usage: prune_corpus.py <corpus_dir> [--count-only] [--workers 8]
"""
import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gates"))
from slip_detect import events  # noqa: E402


def check(p):
    try:
        return p, len(events(p))
    except Exception:
        return p, -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    d = a.corpus
    rows = [json.loads(l) for l in open(f"{d}/metadata.jsonl") if l.strip()]
    kept_rows = [r for r in rows if r.get("file")]
    paths = [f"{d}/{r['file']}" for r in kept_rows]
    flagged = set()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for p, c in ex.map(check, paths):
            if c > 0:
                flagged.add(os.path.basename(p))
    print(f"SCAN {d}: {len(flagged)}/{len(kept_rows)} clips flagged", flush=True)
    if not a.count_only and flagged:
        os.makedirs(f"{d}/quarantine", exist_ok=True)
        for f in flagged:
            shutil.move(f"{d}/{f}", f"{d}/quarantine/{f}")
        with open(f"{d}/metadata.jsonl", "w") as fh:
            for r in rows:
                if r.get("file") in flagged:
                    continue
                fh.write(json.dumps(r) + "\n")
        print(f"PRUNED {d}: kept {len(kept_rows) - len(flagged)}", flush=True)
    print("PRUNE_DONE", d, flush=True)


if __name__ == "__main__":
    main()
