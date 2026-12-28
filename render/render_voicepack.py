#!/usr/bin/env python3
"""Fast render: a Komodo/kikiri checkpoint + a voicepack through the stock
`kokoro` KModel/KPipeline. This is the classic Kokoro path (one averaged style
for the whole text) — use it for probes, gates and speed; use
render/komodo_render.py for melody.

Two traps this script exists to avoid (docs/FINDINGS.md §2-3):
  - kikiri saves weight-norm with the NEW parametrizations API
    (`parametrizations.weight.original0/1`); the pip `kokoro` package builds
    the OLD API (`weight_g/weight_v`). KModel's own loader falls back to
    strict=False silently, which once left 256 decoder tensors RANDOM -> drone.
    We convert the names and load VERIFIED: the only tolerated gaps are
    identity-affine InstanceNorm weights/biases.
  - DataParallel `module.` prefixes are stripped before loading.

Text is rendered in blocks of up to 5 sentences: fewer stitch points sounded
clearly better in a blind test than sentence-by-sentence rendering.

Usage:
    python render/render_voicepack.py <ckpt.pth> <voicepack.pt|stock_voice_name> <out.wav>
        [--text-file FILE] [--speed 1.0] [--lang a]
Voicepacks come from kikiri's scripts/extract_voicepack.py (two-checkpoint
form: --model <stage-2 ckpt> --style-encoder-model <first_stage.pth>).
"""
import argparse
import re

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel, KPipeline

DEFAULT_TEXT = ("The old harbour was quiet that morning. A single boat moved out past the "
                "breakwater, its engine low and steady. On the pier, a woman folded her map, "
                "looked once at the sky, and decided the weather would hold.")

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("voice", help="voicepack .pt, or a stock Kokoro voice name such as af_heart")
ap.add_argument("out")
ap.add_argument("--text-file", default="")
ap.add_argument("--speed", type=float, default=1.0,
                help="keep 1.0 for voices trained on already-slow data (slowing twice degrades)")
ap.add_argument("--lang", default="a", help="KPipeline lang_code: a = en-US, b = en-GB")
ap.add_argument("--block", type=int, default=5, help="sentences per generation block")
a = ap.parse_args()


def strip(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def convert_wn(sd):
    return {k.replace("parametrizations.weight.original0", "weight_g")
             .replace("parametrizations.weight.original1", "weight_v"): v for k, v in sd.items()}


ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)["net"]
cfg = hf_hub_download(repo_id="hexgrad/Kokoro-82M", filename="config.json")
km = KModel(repo_id="hexgrad/Kokoro-82M", config=cfg).to("cpu").eval()
for mod in ["bert", "bert_encoder", "predictor", "text_encoder", "decoder"]:
    missing, unexpected = getattr(km, mod).load_state_dict(convert_wn(strip(ck[mod])), strict=False)
    bad = [k for k in missing if not (k.endswith("norm.weight") or k.endswith("norm.bias"))]
    assert not bad, f"{mod}: missing non-affine keys {bad[:5]}"
    assert not unexpected, f"{mod}: unexpected keys {list(unexpected)[:5]}"
    print(f"loaded {mod} (identity-affine gaps: {len(missing)})")

voice = a.voice if not a.voice.endswith(".pt") else torch.load(a.voice, map_location="cpu", weights_only=False)
text = open(a.text_file).read().strip() if a.text_file else DEFAULT_TEXT
sents = re.split(r"(?<=[.!?])\s+", text)
blocks = [" ".join(sents[i:i + a.block]) for i in range(0, len(sents), a.block)]
pipe = KPipeline(lang_code=a.lang, model=km)
chunks = []
for b in blocks:
    for res in pipe(b, voice=voice, speed=a.speed):
        audio = res[-1] if isinstance(res, tuple) else res.audio
        if audio is None:
            continue
        chunks.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio))
w = np.concatenate(chunks).astype(np.float32)
sf.write(a.out, w, 24000, subtype="PCM_16")
rms = float(np.sqrt((w ** 2).mean()))
dur = len(w) / 24000
print(f"RENDERED {a.out} {dur:.1f}s rms={rms:.4f}")
assert dur > 1.0 and rms > 0.005, "render sanity FAILED (silence or empty)"
# Drone signature: durations saturate near 50 frames/token -> a 4 s sentence
# comes out 28-44 s long. Normal (even slow) speech stays well above 4 chars/s.
cps = len(text) / dur
assert cps > 4.0, f"render sanity FAILED: {cps:.1f} chars/s — exploded durations (drone, or a style vector from the wrong checkpoint)"
