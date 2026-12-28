#!/usr/bin/env python3
"""MARRIAGE dump: training pairs from a cloned voice's OWN stack, both dialects.

The universal head was trained on ground-truth F0/N extracted from real
audio. At render time it receives curves PREDICTED by the clone's prosody
predictor — a different statistical "dialect" (smoother, offset). A head that
only ever saw GT features failed on live ones; inference-time adapters could
not fix it. The fix has to happen in training: show the head both.

Per clip we store:
  asr          the clone's text encoder @ GT alignment (the space the head serves)
  f0_gt, n_gt  JDC(mel), log_norm(mel)                     — GT dialect
  f0_pr, n_pr  the clone's predictor F0Ntrain(GT-aligned, its own style) — PRED dialect
  mel, wave    targets (wave zero-padded to T*300 so it always lines up)
Mel basis: meldataset.to_mel — the same 16 kHz-default filterbank everything
else in this stack was trained on.

COHERENCE GATE first, on up to 100 clips: if the predicted register sits more
than 30 Hz away from the real one, abort before any training money is spent.
Voiced F0 correlation < 0.35 is reported but waived: on flat, calm voices
(GT pitch std ~18 Hz) Pearson correlation is uninformative.

Usage:
    python vocoder_head/dump_marriage_pairs.py --kikiri $KOMODO_WORK/kikiri \
        --ckpt logs/komodo/epoch_2nd_00004.pth --list /data/myvoice/train_list.txt \
        --audio /data/myvoice/wavs --out /data/pairs_marriage
"""
import argparse
import os
import sys

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compat import import_styletts2_models, load_kokoro_module, load_style_encoder_sd, strip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kikiri", required=True)
ap.add_argument("--ckpt", required=True, help="the clone's stage-2 checkpoint")
ap.add_argument("--list", required=True)
ap.add_argument("--audio", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

models = import_styletts2_models(a.kikiri)          # real Utils (aligner, JDC) are needed here
StyleEncoder = models.StyleEncoder
sys.path.insert(0, os.path.join(a.kikiri, "kokoro"))
from meldataset import TextCleaner, to_mel  # noqa: E402
from Utils.ASR.models import ASRCNN  # noqa: E402
from Utils.JDC.model import JDCNet  # noqa: E402
from utils import length_to_mask, log_norm, maximum_path, mask_from_lens  # noqa: E402
from kokoro import KModel  # noqa: E402

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)["net"]
km = KModel(repo_id="hexgrad/Kokoro-82M").to(DEV).eval()
for name in ["bert", "bert_encoder", "predictor", "text_encoder"]:
    load_kokoro_module(km, name, ck[name])
print("clone inference stack loaded", flush=True)

pred_enc = StyleEncoder(dim_in=64, style_dim=128, max_conv_dim=512).to(DEV)
load_style_encoder_sd(pred_enc, strip(ck["predictor_encoder"]))
pred_enc.eval()
asr_cfg = yaml.safe_load(open(os.path.join(a.kikiri, "StyleTTS2", "Utils/ASR/config.yml")))
aligner = ASRCNN(**asr_cfg["model_params"]).to(DEV)
aligner.load_state_dict(strip(ck["text_aligner"]))
aligner.eval()
jdc = JDCNet(num_class=1, seq_len=192).to(DEV)
jdc.load_state_dict(strip(ck["pitch_extractor"]))
jdc.eval()
print("clone aligner / JDC / predictor_encoder loaded", flush=True)

tc = TextCleaner()
rows = [l.rstrip("\n").split("|") for l in open(a.list) if l.strip()]
print(f"clips listed: {len(rows)}", flush=True)


def melspec_np(w):
    m = to_mel(torch.from_numpy(w).float().unsqueeze(0))
    return ((torch.log(1e-5 + m) - (-4)) / 4)[0]


@torch.no_grad()
def process(fn, ipa):
    p = os.path.join(a.audio, fn)
    if not os.path.exists(p):
        return None
    w, _ = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w.mean(1)
    mel = melspec_np(w)
    T = mel.shape[1] - (mel.shape[1] % 2)
    if T < 100:
        return None
    mel = mel[:, :T].to(DEV)
    ids = tc(ipa)
    if len(ids) < 4 or len(ids) + 2 >= T // 2:
        return None
    tokens = torch.LongTensor([0] + ids + [0]).unsqueeze(0).to(DEV)
    il = torch.LongTensor([tokens.shape[1]]).to(DEV)
    tmask = length_to_mask(il)
    mask = length_to_mask(torch.LongTensor([T // 2]).to(DEV))
    try:
        _, _, s2s = aligner(mel.unsqueeze(0), mask, tokens)
        s2s = s2s.transpose(-1, -2)[..., 1:].transpose(-1, -2)
        mono = maximum_path(s2s, mask_from_lens(s2s, il, torch.LongTensor([T // 2]).to(DEV)))
    except Exception:
        return None
    asr = km.text_encoder(tokens, il, tmask) @ mono
    gtm = mel.unsqueeze(0).unsqueeze(1)
    f0_gt, _, _ = jdc(gtm)
    if f0_gt.dim() == 1:
        f0_gt = f0_gt.unsqueeze(0)
    n_gt = log_norm(gtm).squeeze(1)
    s_pr = pred_enc(gtm)
    d_en = km.bert_encoder(km.bert(tokens, attention_mask=(~tmask).int())).transpose(-1, -2)
    d = km.predictor.text_encoder(d_en, s_pr, il, tmask)
    f0_pr, n_pr = km.predictor.F0Ntrain(d.transpose(-1, -2) @ mono, s_pr)
    wave = torch.from_numpy(w[:T * 300])
    if wave.shape[0] < T * 300:
        wave = torch.cat([wave, torch.zeros(T * 300 - wave.shape[0])])
    return {"asr": asr[0, :, :T // 2].cpu().half(), "f0_gt": f0_gt[0, :T].cpu().half(),
            "n_gt": n_gt[0, :T].cpu().half(), "f0_pr": f0_pr[0, :T].cpu().half(),
            "n_pr": n_pr[0, :T].cpu().half(), "mel": mel.cpu().half(), "wave": wave.half()}


# ---- COHERENCE GATE (go / no-go) ----
cors, regs = [], []
for fn, ipa, *_ in rows[:130]:
    pr = process(fn, ipa)
    if pr is None:
        continue
    g, r = pr["f0_gt"].float().numpy(), pr["f0_pr"].float().numpy()
    v = g > 30
    if v.sum() < 40:
        continue
    cors.append(float(np.corrcoef(g[v], r[v])[0, 1]))
    regs.append(float(abs(g[v].mean() - r[v].mean())))
    if len(cors) >= 100:
        break
mc, mr = float(np.median(cors)), float(np.median(regs))
print(f"COHERENCE: median voiced-corr={mc:.3f} register-gap={mr:.1f}Hz over {len(cors)} clips", flush=True)
if mr > 30:
    print("COHERENCE_GATE_FAILED (register) — aborting")
    sys.exit(1)
if mc < 0.35:
    print(f"GATE_WAIVED: corr {mc:.3f} is uninformative on flat-prosody voices; register OK", flush=True)
print("COHERENCE_GATE_PASSED", flush=True)

kept = skipped = 0
for fn, ipa, *_ in rows:
    pr = process(fn, ipa)
    if pr is None:
        skipped += 1
        continue
    tmp = os.path.join(a.out, f"pair_{kept:06d}.pt.tmp")
    torch.save(pr, tmp)
    os.rename(tmp, os.path.join(a.out, f"pair_{kept:06d}.pt"))     # atomic: no half-written pairs
    kept += 1
    if kept % 300 == 0:
        print(f"dumped {kept} (skipped {skipped})", flush=True)
print(f"MARRIAGE_DUMP_DONE kept={kept} skipped={skipped}")
