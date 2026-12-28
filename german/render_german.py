#!/usr/bin/env python3
"""German render: a Komodo/kikiri checkpoint + voicepack, espeak-German phonemes.

There is no German language module in misaki/KPipeline, so we phonemize with
espeak (through misaki's EspeakG2P) and call KModel.forward directly with the
phoneme string. Three German-specific rules:
  - real umlauts in the text: espeak reads "duerfen" as gibberish, and a blind
    ue->ü replacement breaks words like "Steuer" and "aktuell"
  - `ʏ` -> `y`, the training corpus convention (Kokoro's table lacks `ʏ`)
  - when a word sounds wrong, print its phonemes before touching the model

Usage:
    python german/render_german.py <ckpt.pth> <voicepack.pt> <out.wav> [--text-file FILE] [--speed 1.0]
"""
import argparse

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel
from misaki import espeak

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("voicepack")
ap.add_argument("out")
ap.add_argument("--text-file", default="")
ap.add_argument("--speed", type=float, default=1.0)
a = ap.parse_args()
TXT = open(a.text_file).read().strip() if a.text_file else \
    "Der Zug fuhr langsam aus dem Bahnhof, und draußen zog die Stadt in der Abendsonne vorbei."


def strip(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def convert_wn(sd):
    return {k.replace("parametrizations.weight.original0", "weight_g")
             .replace("parametrizations.weight.original1", "weight_v"): v for k, v in sd.items()}


ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)["net"]
cfg = hf_hub_download("hexgrad/Kokoro-82M", "config.json")
km = KModel(repo_id="hexgrad/Kokoro-82M", config=cfg).to("cpu").eval()
for mod in ["bert", "bert_encoder", "predictor", "text_encoder", "decoder"]:
    missing, unexpected = getattr(km, mod).load_state_dict(convert_wn(strip(ck[mod])), strict=False)
    bad = [k for k in missing if not (k.endswith("norm.weight") or k.endswith("norm.bias"))]
    assert not bad and not unexpected, f"{mod}: load mismatch {bad[:3]} {list(unexpected)[:3]}"
    print("loaded", mod, flush=True)

g = espeak.EspeakG2P(language="de")
ph = g(TXT)
ph = ph[0] if isinstance(ph, tuple) else ph
ph = ph.replace("ʏ", "y")
dropped = sorted(set(c for c in ph if c not in km.vocab and c != " "))
if dropped:
    print("WARNING: symbols dropped at render:", dropped, flush=True)
ids = [v for v in map(km.vocab.get, ph) if v is not None]
print(f"phonemes: {ph[:70]}\n#tokens: {len(ids)}", flush=True)
vp = torch.load(a.voicepack, map_location="cpu", weights_only=False)   # (510, 1, 256)
ref_s = vp[min(len(ids), vp.shape[0] - 1)]
with torch.no_grad():
    audio = km(ph, ref_s, a.speed)
audio = np.squeeze(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)).astype(np.float32)
sf.write(a.out, audio, 24000)
print(f"RENDERED {len(audio) / 24000:.1f}s -> {a.out}", flush=True)
