#!/usr/bin/env python3
"""FLOW METRICS: does the model time words the way the speaker does?

A listener's complaint like "it speeds up on one word and drags the next" or
"every syllable is the same length" is about DURATIONS, so we measure them,
paired on the SAME texts:

  GT     the real corpus audio's per-phoneme durations, from the checkpoint's
         own text_aligner + monotonic alignment (exactly how training gets d_gt)
  MODEL  the duration predictor's pred_dur for the same phoneme string

Per utterance:
  word_cv      coefficient of variation of per-word mean phoneme duration
  jitter       mean |log(d[i+1]/d[i])| over consecutive phonemes — LOCAL
               contrast between neighbouring sounds (long vs short vowels).
               Real speech in one German corpus measured 0.45; a clone trained
               without style losses measured 0.11 † (every syllable about the
               same length). († = internal voice; see README.)
  rate         mean frames per phoneme
Paired: phoneme_corr and word_corr between MODEL and GT durations.

Verdict = MODEL metrics move toward GT across checkpoints.

Usage:
  python gates/flow_metrics.py --kikiri $KOMODO_WORK/kikiri --config /data/myvoice/config.yml \
      --ckpt logs/komodo/epoch_2nd_00004.pth --voicepack vp.pt --label ep4 \
      --list /data/myvoice/train_list.txt --audio-root /data/myvoice/wavs [--n-clips 24]
Prints one JSON line.
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--kikiri", required=True)
ap.add_argument("--config", required=True, help="training config (for ASR_path / ASR_config)")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--voicepack", required=True)
ap.add_argument("--label", default="ckpt")
ap.add_argument("--list", required=True, help="wav|phonemes|spk list")
ap.add_argument("--audio-root", required=True)
ap.add_argument("--aligner-ckpt", default="", help="take text_aligner from this ckpt (default: --ckpt)")
ap.add_argument("--filter", default="", help="only list rows whose wav path contains this")
ap.add_argument("--n-clips", type=int, default=24)
a = ap.parse_args()

ST2 = os.path.join(a.kikiri, "StyleTTS2")
sys.path.insert(0, ST2)
sys.path.insert(0, os.path.join(a.kikiri, "kokoro"))
from huggingface_hub import hf_hub_download  # noqa: E402
from kokoro import KModel  # noqa: E402
from meldataset import to_mel, mean as MEL_MEAN, std as MEL_STD  # noqa: E402
from models import load_ASR_models  # noqa: E402
from utils import maximum_path, mask_from_lens, length_to_mask  # noqa: E402

DEV = "cpu"


def strip(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def convert_wn(sd):
    return {k.replace("parametrizations.weight.original0", "weight_g")
             .replace("parametrizations.weight.original1", "weight_v"): v for k, v in sd.items()}


def word_metrics(durs, ph_tokens, space_id):
    words, cur = [], []
    for d, t in zip(durs, ph_tokens):
        if t == space_id:
            if cur:
                words.append(cur)
            cur = []
        else:
            cur.append(d)
    if cur:
        words.append(cur)
    words = [w for w in words if len(w) >= 2]
    if len(words) < 3:
        return None
    word_rate = np.array([np.mean(w) for w in words])
    d = np.asarray(durs, dtype=float)
    d = d[d > 0]
    jitter = float(np.mean(np.abs(np.diff(np.log(d))))) if len(d) > 2 else float("nan")
    return {"word_cv": float(word_rate.std() / max(word_rate.mean(), 1e-6)), "jitter": jitter,
            "rate": float(d.mean())}


def rel(p):
    return p if os.path.isabs(p) else os.path.join(ST2, p)


cfg = yaml.safe_load(open(a.config))
aligner = load_ASR_models(rel(cfg["ASR_path"]), rel(cfg["ASR_config"]))
state = torch.load(a.ckpt, map_location="cpu", weights_only=False)["net"]
al_state = torch.load(a.aligner_ckpt, map_location="cpu", weights_only=False)["net"] if a.aligner_ckpt else state
al_sd = strip(al_state["text_aligner"])
own = aligner.state_dict()
matched = sum(1 for k, v in al_sd.items() if k in own and own[k].shape == v.shape)
assert matched >= 0.9 * len(al_sd), f"aligner load phantom: {matched}/{len(al_sd)}"
aligner.load_state_dict(al_sd, strict=False)
print(f"aligner loaded ({matched}/{len(al_sd)} tensors matched)", file=sys.stderr)
aligner = aligner.to(DEV).eval()

km_cfg = hf_hub_download("hexgrad/Kokoro-82M", "config.json")
km = KModel(repo_id="hexgrad/Kokoro-82M", config=km_cfg).to(DEV).eval()
for mod in ["bert", "bert_encoder", "predictor", "text_encoder", "decoder"]:
    getattr(km, mod).load_state_dict(convert_wn(strip(state[mod])), strict=False)
vp = torch.load(a.voicepack, map_location="cpu", weights_only=False)
space_id = km.vocab.get(" ")

rows = [l.rstrip("\n").split("|") for l in open(a.list) if l.strip()]
rows = [r for r in rows if len(r) >= 2 and (not a.filter or a.filter in r[0])][:400]
rng = np.random.default_rng(7)
pick = rng.choice(len(rows), size=min(a.n_clips, len(rows)), replace=False)

gt_all, md_all, corr_all, wcorr_all = [], [], [], []
for i in pick:
    wav_name, ph = rows[i][0], rows[i][1]
    ids = [v for v in map(km.vocab.get, ph) if v is not None]
    if len(ids) < 20 or len(ids) > 400:
        continue
    tokens = torch.LongTensor([[0, *ids, 0]]).to(DEV)
    with torch.no_grad():
        ref_s = vp[min(len(ids), vp.shape[0] - 1)].to(DEV)
        input_lengths = torch.LongTensor([tokens.shape[-1]]).to(DEV)
        text_mask = torch.arange(input_lengths.max()).unsqueeze(0).expand(1, -1).type_as(input_lengths)
        text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1)).to(DEV)
        bert_dur = km.bert(tokens, attention_mask=(~text_mask).int())
        d_en = km.bert_encoder(bert_dur).transpose(-1, -2)
        d = km.predictor.text_encoder(d_en, ref_s[:, 128:], input_lengths, text_mask)
        x, _ = km.predictor.lstm(d)
        dur = torch.sigmoid(km.predictor.duration_proj(x)).sum(axis=-1)
        pred_dur = torch.round(dur).clamp(min=1).long().squeeze().cpu().numpy()
    m = word_metrics(pred_dur[1:-1], ids, space_id)
    if m:
        md_all.append(m)
    try:
        wave, sr = sf.read(os.path.join(a.audio_root, wav_name), dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if sr != 24000:
            wave = torchaudio.functional.resample(torch.from_numpy(wave).unsqueeze(0), sr, 24000).squeeze(0).numpy()
        mel = to_mel(torch.from_numpy(wave).float())          # the TRAINING mel basis
        mel = ((torch.log(1e-5 + mel.unsqueeze(0)) - MEL_MEAN) / MEL_STD).to(DEV)
        step = 2 ** aligner.n_down
        mel = mel[..., : (mel.shape[-1] // step) * step]       # crop as training does
        mel_len = mel.shape[-1]
        with torch.no_grad():
            mil = torch.LongTensor([mel_len]).to(DEV)
            mask = length_to_mask(mil // step).to(DEV)
            _, _, s2s_attn = aligner(mel, mask, tokens)
            s2s_attn = s2s_attn.transpose(-1, -2)[..., 1:].transpose(-1, -2)
            mask_ST = mask_from_lens(s2s_attn, input_lengths, mil // step)
            d_gt = maximum_path(s2s_attn, mask_ST).sum(axis=-1).squeeze().cpu().numpy()
        g = word_metrics(d_gt[1:-1], ids, space_id)
        if g:
            gt_all.append(g)
        pa = np.asarray(pred_dur[1:-1], dtype=float)
        pb = np.asarray(d_gt[1:-1], dtype=float)
        if len(pa) == len(pb) and len(pa) > 5 and pa.std() > 0 and pb.std() > 0:
            corr_all.append(float(np.corrcoef(pa, pb)[0, 1]))
            wa, wb, ca, cb = [], [], [], []
            for da, db, t in zip(pa, pb, ids):
                if t == space_id:
                    if ca:
                        wa.append(np.mean(ca)); wb.append(np.mean(cb))
                    ca, cb = [], []
                else:
                    ca.append(da); cb.append(db)
            if ca:
                wa.append(np.mean(ca)); wb.append(np.mean(cb))
            if len(wa) > 3 and np.std(wa) > 0 and np.std(wb) > 0:
                wcorr_all.append(float(np.corrcoef(wa, wb)[0, 1]))
    except Exception as e:
        print(f"gt skip {wav_name}: {type(e).__name__}: {e}", file=sys.stderr)


def agg(rs):
    if not rs:
        return None
    return {k: round(float(np.mean([r[k] for r in rs])), 4) for k in ["word_cv", "jitter", "rate"]}


print(json.dumps({
    "label": a.label, "n_model": len(md_all), "n_gt": len(gt_all),
    "MODEL": agg(md_all), "GT": agg(gt_all),
    "phoneme_corr": round(float(np.mean(corr_all)), 4) if corr_all else None,
    "word_corr": round(float(np.mean(wcorr_all)), 4) if wcorr_all else None,
    "n_corr": len(corr_all),
}))
