#!/usr/bin/env python3
"""KOKORO TRACK ONLY. Komodo melody renderer for Kokoro-82M-based checkpoints:
per-sentence style sampling + pitch-centre lock.

For the default engine (fine-tunes of the official StyleTTS2-LibriTTS
checkpoint) use render/komodo_session.py instead: different front end
(espeak), different symbol table, and the certified champion formula.

Why: a Kokoro voicepack is ONE style vector averaged over hundreds of clips,
and every sentence is conditioned on it, so every sentence gets the same
flattened melody. Komodo checkpoints carry a trained style-diffusion module
(configs/komodo_melody.yml turns it on), so instead of reusing the average we
SAMPLE a fresh, text-conditioned style for every sentence — StyleTTS2's own
long-form inference — and then remove the one side effect that sampling has:
the pitch centre wanders between sentences, which listeners hear as "recorded
on different days". The lock fixes the centre and keeps the movement inside
each sentence. Full explanation and numbers: docs/MELODY.md.

The defaults are the configuration that won our blind test on the Kokoro
track († internal voice):
  t=0.5               carry-over of the previous sentence's style (1.0 = flat)
  embedding_scale=1.5 classifier-free guidance: how strongly text drives delivery
  alpha=0.0           timbre (acoustic half) is never re-sampled -> identity holds
  beta=0.7            share of SAMPLED prosody vs the anchor's prosody
  anchor=blend        each sentence's anchor = 1/2 corpus average + 1/2 a random
                      real clip (+27% on our melody metric vs the average alone †)
  pitch_lock=1.0      every sentence's voiced median shifted onto one target
  best_of=1           ONE honest sample per sentence. Machine-picked best-of-N
                      lost blind tests (7/10 and 5/10 vs 9/10 †) and shrank the
                      melody range (133 -> 101 Hz †). Locked behind ALLOW_BESTOF=1.
  native decoder      the vocoder head was NOT validated with sampled styles
                      (see docs/VOCODER_HEAD.md); this script never uses it.

Requirements: a kikiri-tts checkout (StyleTTS2 fork with the 178-symbol Kokoro
table) and a Komodo stage-2 checkpoint that contains a `diffusion` module.

Usage:
    python render/komodo_render.py --kikiri $KOMODO_WORK/kikiri \
        --config /data/myvoice/config.yml --ckpt logs/komodo/epoch_2nd_00004.pth \
        --refs /data/myvoice/wavs --script render/texts/long_form_en.txt \
        --out out/ [--baseline] [--british]

Writes <out>/komodo.wav (and <out>/baseline_flat.wav with --baseline) plus
<out>/melody_report.json with the metrics used in docs/MELODY.md.
Adapted from our Kokoro-era melody renderer. († = measured on our internal
voices; see README.)
"""
import argparse
import glob
import json
import os
import re
import sys
import warnings

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml

warnings.filterwarnings("ignore")
SR = 24000

ap = argparse.ArgumentParser()
ap.add_argument("--kikiri", required=True, help="kikiri-tts checkout")
ap.add_argument("--config", required=True, help="the training config.yml of this checkpoint")
ap.add_argument("--ckpt", required=True, help="Komodo stage-2 checkpoint (.pth)")
ap.add_argument("--refs", required=True, help="folder of the speaker's real training clips (.wav)")
ap.add_argument("--script", required=True, help="text file; sentences are split on . ! ?")
ap.add_argument("--out", required=True)
ap.add_argument("--n-refs", type=int, default=40)
ap.add_argument("--steps", type=int, default=5, help="diffusion sampler steps")
ap.add_argument("--t", type=float, default=0.5)
ap.add_argument("--embedding-scale", type=float, default=1.5)
ap.add_argument("--alpha", type=float, default=0.0)
ap.add_argument("--beta", type=float, default=0.7)
ap.add_argument("--anchor", choices=["blend", "avg", "varied"], default="blend")
ap.add_argument("--pitch-lock", type=float, default=1.0, help="0 = off, 1 = centres fully aligned")
ap.add_argument("--best-of", type=int, default=1)
ap.add_argument("--speed", type=float, default=1.0, help="<1 lengthens phonemes natively (not a time-stretch)")
ap.add_argument("--endfix", action="store_true",
                help="give the last 3 phonemes +35%% time and add 30/80 ms micro-fades (sentence-end cut-off fix)")
ap.add_argument("--vgate", action="store_true",
                help="zero predicted F0 in the 15%% lowest-energy frames before the lock")
ap.add_argument("--gap", type=float, default=0.55, help="seconds of true silence between sentences")
ap.add_argument("--british", action="store_true", help="en-GB G2P; must match training prep")
ap.add_argument("--baseline", action="store_true", help="also render the old flat averaged-style version")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

if a.best_of > 1 and os.environ.get("ALLOW_BESTOF") != "1":
    raise SystemExit(
        f"REFUSING best_of={a.best_of}: machine-picked best-of-N was ear-rejected\n"
        "  (7/10 and 5/10 vs the single-sample 9/10) and shrank the melody range.\n"
        "  Set ALLOW_BESTOF=1 only when a HUMAN picks the takes.")

os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed)
np.random.seed(a.seed)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MP = os.path.join(a.kikiri, "StyleTTS2")
sys.path.insert(0, MP)          # kikiri's StyleTTS2 fork (models, kokoro_symbols, sampler)
_tl = torch.load
torch.load = lambda *x, **k: _tl(*x, **{**k, "weights_only": False})

from models import build_model, load_ASR_models, load_F0_models  # noqa: E402
from meldataset import TextCleaner  # noqa: E402
from utils import length_to_mask, recursive_munch  # noqa: E402
from kokoro_symbols import dicts as KSYM  # noqa: E402
from misaki import en as misaki_en  # noqa: E402
from transformers import AlbertConfig  # noqa: E402
from kokoro.modules import CustomAlbert  # noqa: E402
from Modules.diffusion.sampler import DiffusionSampler, ADPM2Sampler, KarrasSchedule  # noqa: E402
import torchaudio  # noqa: E402

# ------------------------------------------------------------------ model
cfg = yaml.safe_load(open(a.config))
mp_ = recursive_munch(cfg["model_params"])
bert = CustomAlbert(AlbertConfig(vocab_size=mp_.n_token, **cfg["model_params"]["plbert"]))
ta = load_ASR_models(os.path.join(MP, "Utils/ASR/epoch_00080.pth"), os.path.join(MP, "Utils/ASR/config.yml"))
pe = load_F0_models(os.path.join(MP, "Utils/JDC/bst.t7"))
model = build_model(mp_, ta, pe, bert)

ck = torch.load(a.ckpt, map_location="cpu")
ck = ck.get("net", ck)
WANT = ["bert", "bert_encoder", "predictor", "text_encoder", "decoder",
        "style_encoder", "predictor_encoder", "diffusion"]
for name in WANT:
    assert name in ck, f"checkpoint has no '{name}' — train with configs/komodo_melody.yml to get a diffusion module"
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in ck[name].items()}
    mod = getattr(model, name)
    own = mod.state_dict()
    m = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    # A silent partial load once cost two days chasing a checkpoint that was never loaded.
    assert len(m) >= 0.90 * len(own), f"{name}: PHANTOM LOAD {len(m)}/{len(own)}"
    mod.load_state_dict(m, strict=False)
    print(f"[load] {name:18} {len(m)}/{len(own)}", flush=True)
for k in model:
    if model[k] is not None:
        model[k] = model[k].to(DEV).eval()

DEC_TYPE = cfg["model_params"]["decoder"]["type"]
print(f"[cfg] decoder type = {DEC_TYPE}  device = {DEV}", flush=True)
sampler = DiffusionSampler(model.diffusion.diffusion, sampler=ADPM2Sampler(),
                           sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0),
                           clamp=False)

# The training mel basis: StyleTTS2's meldataset builds MelSpectrogram WITHOUT
# sample_rate, i.e. torchaudio's 16 kHz default, on 24 kHz audio. Match it.
sty_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300).to(DEV)


def preprocess(y):
    return (torch.log(1e-5 + sty_mel(torch.from_numpy(y).float().to(DEV))) + 4) / 4


g2p = misaki_en.G2P(trf=False, british=a.british, fallback=None)
tc = TextCleaner()
print(f"[g2p] dialect = {'en-GB' if a.british else 'en-US'}", flush=True)


def phonemes(text):
    ps, _ = g2p(text.strip())
    ps = ps.replace("̃", "")
    return "".join(c for c in ps if c in KSYM)


# ------------------------------------------------------------------ reference styles
def compute_style(path):
    wave, _ = librosa.load(path, sr=SR)
    audio, _ = librosa.effects.trim(wave, top_db=30)
    mel = preprocess(audio).unsqueeze(0).unsqueeze(1)
    with torch.no_grad():
        ref_s = model.style_encoder(mel)          # acoustic half (timbre)
        ref_p = model.predictor_encoder(mel)      # prosodic half (melody)
    return torch.cat([ref_s, ref_p], dim=1)       # [1, 256]


refs = sorted(glob.glob(os.path.join(a.refs, "*.wav")))[: a.n_refs]
assert refs, f"no reference wavs in {a.refs}"
R = torch.cat([compute_style(p) for p in refs], 0)
ref_avg = R.mean(0, keepdim=True)                 # the old flat voicepack-style average
print(f"[ref] {len(refs)} clips | prosodic-half per-clip spread {float(R[:, 128:].std(0).mean()):.4f} "
      f"| acoustic-half {float(R[:, :128].std(0).mean()):.4f}", flush=True)


def _shift(x):
    if DEC_TYPE != "hifigan":
        return x
    y = torch.zeros_like(x)
    y[:, :, 0] = x[:, :, 0]
    y[:, :, 1:] = x[:, :, 0:-1]
    return y


def _align(il, pred_dur):
    aln = torch.zeros(int(il.item()), int(pred_dur.sum().item()), device=DEV)
    c = 0
    for i in range(aln.size(0)):
        aln[i, c:c + int(pred_dur[i].item())] = 1
        c += int(pred_dur[i].item())
    return aln


def _encode(text):
    tokens = tc(phonemes(text))
    tokens.insert(0, 0)
    tok = torch.LongTensor(tokens).to(DEV).unsqueeze(0)
    il = torch.LongTensor([tok.shape[-1]]).to(DEV)
    tmask = length_to_mask(il).to(DEV)
    return tok, il, tmask


@torch.no_grad()
def _pred_f0(d_en, sty, il, tmask):
    d = model.predictor.text_encoder(d_en, sty, il, tmask)
    x, _ = model.predictor.lstm(d)
    pd_ = torch.round(torch.sigmoid(model.predictor.duration_proj(x)).sum(axis=-1).squeeze()).clamp(min=1)
    en = _shift(d.transpose(-1, -2) @ _align(il, pd_).unsqueeze(0))
    f0, _ = model.predictor.F0Ntrain(en, sty)
    f = f0.squeeze().cpu().numpy()
    return f[f > 10]


# --- pitch target and a WIDE sanity band, measured on the SAME pathway the
#     render uses: predicted F0 driven by each REAL clip's own style.
PROBE = "Take a slow breath in, and let your shoulders soften."
with torch.no_grad():
    tok, il, tmask = _encode(PROBE)
    bd = model.bert(tok, attention_mask=(~tmask).int())
    den = model.bert_encoder(bd).transpose(-1, -2)
    stats = []
    for i in range(min(30, R.shape[0])):
        f = _pred_f0(den, R[i:i + 1, 128:], il, tmask)
        if len(f) >= 5:
            stats.append((float(np.median(f)), float(np.percentile(f, 90) - np.percentile(f, 10))))
meds, rngs = [s[0] for s in stats], [s[1] for s in stats]
F0_LO, F0_HI = np.percentile(meds, 10), np.percentile(meds, 90)
RG_LO, RG_HI = np.percentile(rngs, 10), np.percentile(rngs, 90)
F0_WLO, F0_WHI = F0_LO - 1.5 * (F0_HI - F0_LO), F0_HI + 1.5 * (F0_HI - F0_LO)
RG_WLO, RG_WHI = max(5.0, RG_LO - 1.5 * (RG_HI - RG_LO)), RG_HI + 1.5 * (RG_HI - RG_LO)
PITCH_TARGET = float(np.median(meds))
print(f"[pitchlock] strength {a.pitch_lock} | target centre {PITCH_TARGET:.1f} Hz", flush=True)


@torch.no_grad()
def render_sentence(text, ref_s, s_prev, timbre, sample=True):
    tok, il, tmask = _encode(text)
    t_en = model.text_encoder(tok, il, tmask)
    bert_dur = model.bert(tok, attention_mask=(~tmask).int())
    d_en = model.bert_encoder(bert_dur).transpose(-1, -2)

    if sample:
        cands = []
        for _ in range(max(1, a.best_of)):
            c = sampler(noise=torch.randn((1, 256)).unsqueeze(1).to(DEV), embedding=bert_dur,
                        embedding_scale=a.embedding_scale, features=ref_s,
                        num_steps=a.steps).squeeze(1)
            if s_prev is not None:
                c = a.t * s_prev + (1 - a.t) * c
            f = _pred_f0(d_en, a.beta * c[:, 128:] + (1 - a.beta) * ref_s[:, 128:], il, tmask)
            if len(f) < 5:
                continue
            med = float(np.median(f))
            rng = float(np.percentile(f, 90) - np.percentile(f, 10))
            sane = (F0_WLO <= med <= F0_WHI) and (RG_WLO <= rng <= RG_WHI)
            cands.append((sane, c))
        ok = [c for s, c in cands if s]
        if ok:
            s_pred = ok[np.random.randint(len(ok))]      # random survivor: variety kept
        elif cands:
            s_pred = cands[0][1]
        else:
            s_pred = sampler(noise=torch.randn((1, 256)).unsqueeze(1).to(DEV), embedding=bert_dur,
                             embedding_scale=a.embedding_scale, features=ref_s,
                             num_steps=a.steps).squeeze(1)
        ref = a.alpha * s_pred[:, :128] + (1 - a.alpha) * timbre[:, :128]   # alpha=0: timbre fixed
        s = a.beta * s_pred[:, 128:] + (1 - a.beta) * ref_s[:, 128:]       # melody still varies
        s_pred = torch.cat([ref, s], dim=-1)
    else:                                                                    # BASELINE: flat style
        s_pred = ref_s.clone()
        s = s_pred[:, 128:]

    d = model.predictor.text_encoder(d_en, s, il, tmask)
    x, _ = model.predictor.lstm(d)
    duration = torch.sigmoid(model.predictor.duration_proj(x)).sum(axis=-1) / a.speed
    pred_dur = torch.round(duration.squeeze()).clamp(min=1)
    if a.endfix and pred_dur.shape[0] > 4:
        # the duration predictor shortchanges the final phonemes -> words stop mid-decay
        pred_dur[-3:] = torch.round(pred_dur[-3:].float() * 1.35).clamp(min=1)
    aln = _align(il, pred_dur)
    en = _shift(d.transpose(-1, -2) @ aln.unsqueeze(0))
    F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
    if a.vgate:
        thr = torch.quantile(N_pred, 0.15)
        F0_pred = torch.where(N_pred <= thr, torch.zeros_like(F0_pred), F0_pred)
    if a.pitch_lock > 0:
        v = F0_pred[F0_pred > 10]
        if v.numel() > 5:
            ratio = PITCH_TARGET / torch.median(v).clamp(min=1e-3)
            ratio = 1.0 + a.pitch_lock * (ratio - 1.0)
            # multiplicative: the contour's relative shape is untouched
            F0_pred = torch.where(F0_pred > 10, F0_pred * ratio, F0_pred)
    asr = _shift(t_en @ aln.unsqueeze(0))
    out = model.decoder(asr, F0_pred, N_pred, s_pred[:, :128])
    return out.squeeze().cpu().numpy(), s_pred, F0_pred.squeeze().cpu().numpy()


raw = open(a.script).read()
SCRIPT = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip()]
print(f"[script] {len(SCRIPT)} sentences from {os.path.basename(a.script)}", flush=True)


def run(name, sample):
    wavs, f0s, s_prev = [], [], None
    for line in SCRIPT:
        if sample and a.anchor == "blend":
            j = np.random.randint(R.shape[0])
            anchor = 0.5 * ref_avg + 0.5 * R[j:j + 1]        # halfway out from the mean
        elif sample and a.anchor == "varied":
            j = np.random.randint(R.shape[0])
            anchor = R[j:j + 1]
        else:
            anchor = ref_avg
        w, s_prev, f0 = render_sentence(line, anchor, s_prev, ref_avg, sample=sample)
        w = w / (np.abs(w).max() + 1e-9) * 0.9
        if a.endfix:
            fi, fo = int(SR * 0.03), int(SR * 0.08)
            if len(w) > fi + fo:
                w[:fi] *= np.linspace(0, 1, fi)
                w[-fo:] *= np.linspace(1, 0, fo)
        wavs += [w, np.zeros(int(SR * a.gap), dtype=np.float32)]
        f0s.append(f0[f0 > 10])
    full = np.concatenate(wavs).astype(np.float32)
    sf.write(os.path.join(a.out, f"{name}.wav"), full, SR)
    med = [float(np.median(f)) for f in f0s if len(f) > 5]
    spread = [float(np.percentile(f, 90) - np.percentile(f, 10)) for f in f0s if len(f) > 5]
    rep = dict(seconds=round(len(full) / SR, 1),
               centre_variation_hz=round(float(np.std(med)), 2),     # between sentences: MINIMISE
               range_mean_hz=round(float(np.mean(spread)), 1),       # within sentences: keep/raise
               range_variation_hz=round(float(np.std(spread)), 2))
    print(f"[render] {name:14} {rep['seconds']:6.1f}s  centre variation {rep['centre_variation_hz']:6.2f} Hz  "
          f"mean range {rep['range_mean_hz']:5.1f} Hz", flush=True)
    return rep


report = {"settings": vars(a), "pitch_target_hz": PITCH_TARGET}
report["komodo"] = run("komodo", sample=True)
if a.baseline:
    report["baseline_flat"] = run("baseline_flat", sample=False)
json.dump(report, open(os.path.join(a.out, "melody_report.json"), "w"), indent=1)
print(f"KOMODO_RENDER_DONE -> {a.out}", flush=True)
