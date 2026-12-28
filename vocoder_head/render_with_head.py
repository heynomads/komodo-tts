#!/usr/bin/env python3
"""Render a cloned voice through its married KokoroVocosHead.

The clone supplies text understanding, durations and the F0/N curves (stock
KModel path with a voicepack); the head replaces Kokoro's sine-source decoder
as the "sound stage". The head's style comes from ITS OWN jointly-trained
style encoder: a fingerprint averaged over 20 random real clips of the voice,
rescaled to the clips' mean norm (averaging shrinks the vector; the head was
trained on single-clip norms). Style vectors from the TTS model's own encoder
are a different space — never feed those to the head.

Text is rendered in blocks of 5 sentences (fewer stitch points).

Usage:
    python vocoder_head/render_with_head.py --kikiri $KOMODO_WORK/kikiri \
        --ckpt logs/komodo/epoch_2nd_00004.pth --first-stage logs/komodo/first_stage.pth \
        --head /data/kvhead_marriage/ckpt_mixed_52500.pt --audio /data/myvoice/wavs \
        --text-file render/texts/long_form_en.txt --out married.wav [--speed 1.0]
"""
import argparse
import glob
import os
import random
import re
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compat import import_styletts2_models, load_kokoro_module, load_style_encoder_sd  # noqa: E402
from kvhead import KokoroVocosHead  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kikiri", required=True)
ap.add_argument("--ckpt", required=True, help="the clone's stage-2 checkpoint")
ap.add_argument("--first-stage", required=True, help="its first_stage.pth (voicepack style encoder)")
ap.add_argument("--head", required=True, help="married head checkpoint")
ap.add_argument("--audio", required=True, help="the voice's real training clips")
ap.add_argument("--text-file", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--speed", type=float, default=1.0)
ap.add_argument("--lang", default="a")
a = ap.parse_args()

StyleEncoder = import_styletts2_models(a.kikiri, stub_utils=True).StyleEncoder
from kokoro import KModel, KPipeline  # noqa: E402

hk = torch.load(a.head, map_location="cpu", weights_only=True)
assert hk.get("forward_version", "legacy") == KokoroVocosHead.FORWARD_VERSION, "forward-version mismatch!"
head = KokoroVocosHead()
head.load_state_dict(hk["head"], strict=True)
head.eval()
styler = StyleEncoder(dim_in=64, style_dim=128, max_conv_dim=512)
load_style_encoder_sd(styler, hk["styler"])
styler.eval()
print("HEAD_LOADED", flush=True)

# Training mel basis: no sample_rate argument -> torchaudio's 16 kHz default.
to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
clips = sorted(glob.glob(os.path.join(a.audio, "*.wav")))
assert clips, f"no wavs in {a.audio}"
random.Random(11).shuffle(clips)
styles = []
with torch.no_grad():
    for c in clips[:20]:
        w, _ = sf.read(c, dtype="float32")
        if w.ndim > 1:
            w = w.mean(1)
        m = to_mel(torch.from_numpy(w).float().unsqueeze(0))
        styles.append(styler(((torch.log(1e-5 + m) + 4) / 4).unsqueeze(1)))
s_all = torch.cat(styles, 0)
style = s_all.mean(0, keepdim=True)
style = style * (s_all.norm(dim=1).mean() / style.norm().clamp_min(1e-8))
print("STYLE_OK", flush=True)

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)["net"]
km = KModel(repo_id="hexgrad/Kokoro-82M").to("cpu").eval()
for mod in ["bert", "bert_encoder", "predictor", "text_encoder", "decoder"]:
    load_kokoro_module(km, mod, ck[mod])
print("KMODEL_LOADED", flush=True)


class SwapDecoder(torch.nn.Module):
    def forward(self, asr, F0, N, s):                # s (voicepack timbre) is ignored on purpose
        with torch.no_grad():
            return head(asr, F0, N, style)


km.decoder = SwapDecoder()
vp_path = a.out + ".vp.pt"
r = subprocess.run([sys.executable, os.path.join(a.kikiri, "scripts", "extract_voicepack.py"),
                    "--model", a.ckpt, "--style-encoder-model", a.first_stage, "--audio-dir", a.audio,
                    "--output", vp_path, "--num-samples", "60", "--device", "cpu"],
                   capture_output=True, text=True)
assert os.path.exists(vp_path), r.stdout[-500:] + r.stderr[-500:]
vp = torch.load(vp_path, map_location="cpu", weights_only=False)
pipe = KPipeline(lang_code=a.lang, model=km)
sents = re.split(r"(?<=[.!?])\s+", open(a.text_file).read().strip())
groups = [" ".join(sents[i:i + 5]) for i in range(0, len(sents), 5)]
chunks = []
for gi, g in enumerate(groups):
    for res in pipe(g, voice=vp, speed=a.speed):
        au = res[-1] if isinstance(res, tuple) else res.audio
        if au is not None:
            chunks.append(au.detach().cpu().numpy() if hasattr(au, "detach") else np.asarray(au))
    print(f"block {gi} done", flush=True)
w = np.concatenate(chunks).astype(np.float32)
sf.write(a.out, w, 24000, subtype="PCM_16")
print("RENDERED", round(len(w) / 24000, 1), "sec ->", a.out, flush=True)
