#!/usr/bin/env python3
"""Komodo session renderer: the champion long-form renderer of the default engine
(a fine-tune of the official StyleTTS2-LibriTTS checkpoint, espeak front end).

This is the renderer our certified training pipeline used for every probe and
every final render (PRESET=calm reproduces it exactly). The release adds two
melody knobs, PITCH_LOCK and PITCH_RANGE, and makes PRESET=natural the default
for general speech. What it does, per
script (full explanation: docs/MELODY.md section 3):

  1. split the script into sentences at . ! ? ; a line that is only "Pause."
     becomes silence (GAP_CUE_S), never speech
  2. render one sacrificial sentence zero and discard it, then clear the
     pitch target so the FIRST REAL sentence sets it
  3. per sentence: torch.manual_seed(md5(sentence)) -> one deterministic
     style draw from the diffusion sampler (ADPM2, Karras sigma 0.0001-3.0,
     rho 9, DSTEPS=10 steps, embedding_scale ESCALE=1)
  4. reference style = 1/2 the corpus clip whose words best match the
     sentence (Jaccard) + 1/2 the anchor (the largest = longest clip);
     FULL 256-dim vectors (never recombine the 0:128 / 128:256 halves)
  5. alpha=0.3 / beta=0.7: acoustic half = 0.3 sampled + 0.7 reference,
     prosodic half = 0.7 sampled + 0.3 reference
  6. pitch-centre lock: the median of the first real sentence's predicted F0
     (frames > 30 Hz) is the target; every later sentence's predicted F0 curve
     gets (target - its own median) ADDED. Not neutral: it can move a voice's
     register by a few semitones relative to its source (docs/MELODY.md)
  7. 5 ms fade in / 100 ms fade out per sentence; gaps are digital silence:
     GAP_OPEN_S (3 s) after the first sentence, GAP_CUE_S (6 s) after a
     sentence containing breathe/breath/inhale/exhale, GAP_SENT_S (2 s)
     otherwise. For narration, ~0.45 / 0.3 / 1.2 s reads naturally.
  8. writes <OUT>/session.wav (peak-limited to 0.99), copies the anchor clip to
     <OUT>/ANCHOR_REFERENCE.wav and prints the sentence-centre drift (std of
     per-sentence median F0 over the first 40 sentences).

Environment:
  PRESET       lively (default; alias natural: narration, lock off, PITCH_RANGE 1.25,
               narration pacing) | steady (narration, lock on, melody as
               trained) | calm (the certified meditation renderer: lock on, slow
               pacing). Explicit values of the knobs below win.
  CKPT         stage-2 checkpoint (epoch_2nd_000NN.pth)                [required]
  CFG          its training config.yml (default: the official LibriTTS config)
  ST2DIR       official StyleTTS2 checkout (default ~/st2)
  OUT          output folder (default ~/sesout)
  SESSION_TXT  the script to read (default ~/long_session.txt)
  METADATA     corpus metadata.json, a list of {"clip", "text"} (default ~/work/metadata.json)
  CLIPS_DIR    folder holding those clips (default ~/work/originals)
  REF_PREFIX   only use reference clips whose file name starts with this
               (comma-separated list allowed) - a provenance fence
  ESPEAK_LANG  en-us (default); must match the language the voice was prepped in
  STYLEMODE    matched (default, the certified mode) | fixed | smooth | glue | split
               glue and split recombine style halves: ear-rejected (a
               flickering, bad-connection artifact). Kept for reproducibility only.
  DSTEPS ALPHA BETA ESCALE ANCHOR_W   sampler / blend knobs (10 / 0.3 / 0.7 / 1 / 0.5)
  SPEED        speaking rate: 1 (as trained), 1.1 = 10 % faster, 0.9 = slower (scales every phoneme's length)
  [pause] / [pause 2.5s]  tags anywhere in the script: exactly that much silence there
  PITCH_LOCK   strength of the pitch-centre lock in step 6: 1 (calm preset, the
               certified long-form setting) .. 0 (off: livelier, each
               sentence keeps its own predicted pitch centre)
  PITCH_RANGE  widen each sentence's melody around its own median, in
               log-frequency (1 = unchanged; natural preset 1.25). On the demo voice
               1.25 / 1.4 moved the pitch spread from 3.4 to 3.7 / 3.9
               semitones (the real reader: 4.4), every render passing the
               burst gate with unchanged word accuracy; above ~1.4 the
               decoder stops following
  GAP_SENT_S GAP_CUE_S GAP_OPEN_S     pacing in seconds (natural 0.45 / 1.2 / 0.3, calm 2.0 / 6.0 / 3.0)
  JITTER=1     5.5 Hz micro-jitter on held vowels (tested: no audible gain; off)
  ENDFLOOR ENDFIX_MULT                experimental sentence-end edits (off at 0)
  ANCHOR_CLIP  a clip name in CLIPS_DIR to use as the anchor instead of the longest clip (experimental)
  FIXED_STYLE=1, MIX_REF + MIX        one style for the whole session / blend a
                                      second reference into the identity
  CORRECTOR    path to a learned F0/energy corrector state dict (experimental
               hook, off by default; no corrector ships with Komodo, and the
               one we trained made voices sound older - docs/FINDINGS.md)

Usage (from anywhere):
  CKPT=logs/epoch_2nd_00019.pth CFG=tr/config.yml SESSION_TXT=script.txt OUT=out/ \\
  METADATA=work/metadata.json CLIPS_DIR=work/originals REF_PREFIX=myvoice_ \\
  ST2DIR=/path/to/StyleTTS2 python render/komodo_session.py
"""
import os, sys, glob, json, time, random
import numpy as np, soundfile as sf, torch, yaml, librosa

# PRESET fills in knobs the caller did not set (an explicit env value always wins).
#   lively (default):  narration with more melody - pitch lock off, melody widened 1.25x, narration pacing
#                      (chosen by ear, 5 Dec 2026); "natural" = the same preset
#   steady:            narration that holds one pitch centre - pitch lock on, melody as trained, narration pacing
#   calm:              the certified long-form meditation renderer - pitch lock on, slow pacing
PRESETS = {
    "lively": {"PITCH_LOCK": "0", "PITCH_RANGE": "1.25", "GAP_SENT_S": "0.45", "GAP_OPEN_S": "0.3", "GAP_CUE_S": "1.2"},
    "steady": {"PITCH_LOCK": "1", "PITCH_RANGE": "1", "GAP_SENT_S": "0.45", "GAP_OPEN_S": "0.3", "GAP_CUE_S": "1.2"},
    "calm": {"PITCH_LOCK": "1", "PITCH_RANGE": "1", "GAP_SENT_S": "2.0", "GAP_OPEN_S": "3.0", "GAP_CUE_S": "6.0"},
}
_preset = os.environ.get("PRESET", "lively").strip().lower()
_preset = {"natural": "lively"}.get(_preset, _preset)
if _preset not in PRESETS:
    sys.exit(f"unknown PRESET {_preset!r}; choose one of {sorted(PRESETS)}")
for _k, _v in PRESETS[_preset].items():
    os.environ.setdefault(_k, _v)
print(f"[preset] {_preset}: " + " ".join(f"{k}={os.environ[k]}" for k in PRESETS[_preset]), flush=True)

# ST2DIR env so this runs wherever the official repo was cloned (a hard-coded
# ~/st2 once cost a whole box run when the clone landed elsewhere).
ST2 = os.path.expanduser(os.environ.get("ST2DIR", "~/st2")); os.chdir(ST2); sys.path.insert(0, ST2)
_o = torch.load; torch.load = lambda *a, **k: _o(*a, **{**k, "weights_only": False})
import nltk
for pkg in ["punkt", "punkt_tab"]:
    try: nltk.data.find(f"tokenizers/{pkg}")
    except LookupError: nltk.download(pkg, quiet=True)
from nltk.tokenize import word_tokenize
import phonemizer
from models import build_model, load_ASR_models, load_F0_models
from utils import recursive_munch, length_to_mask
from text_utils import TextCleaner
from Modules.diffusion.sampler import DiffusionSampler, ADPM2Sampler, KarrasSchedule
from Utils.PLBERT.util import load_plbert
import torchaudio

DEV = os.environ.get("KOMODO_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")   # KOMODO_DEVICE=cpu forces the CPU
OUT = os.path.expanduser(os.environ.get("OUT", "~/sesout")); os.makedirs(OUT, exist_ok=True)
textclenaer = TextCleaner()
to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
mean, std = -4, 4
def preprocess(wave):
    wave_tensor = torch.from_numpy(wave).float()
    mel_tensor = to_mel(wave_tensor)
    return (torch.log(1e-5 + mel_tensor.unsqueeze(0)) - mean) / std

def convert(sd):
    out = {}
    for k, v in sd.items():
        if k.endswith(".weight_g"):   out[k[:-9]+".parametrizations.weight.original0"] = v
        elif k.endswith(".weight_v"): out[k[:-9]+".parametrizations.weight.original1"] = v
        else: out[k] = v
    return out

config = yaml.safe_load(open(os.environ.get("CFG", "Models/LibriTTS/config.yml")))
ASR_path = config.get("ASR_path"); ASR_config = config.get("ASR_config")
F0_path = config.get("F0_path"); BERT_path = config.get("PLBERT_dir")
text_aligner = load_ASR_models(ASR_path, ASR_config)
pitch_extractor = load_F0_models(F0_path)
plbert = load_plbert(BERT_path)
model_params = recursive_munch(config["model_params"])
model = build_model(model_params, text_aligner, pitch_extractor, plbert)
params_whole = torch.load(os.environ["CKPT"], map_location="cpu")
params = params_whole["net"]
for key in model:
    if key in params and "discriminator" not in key:
        own = model[key].state_dict()
        for sd in (params[key], convert(params[key])):
            sd = {k.replace("module.",""): v for k,v in sd.items()}
            m = {k:v for k,v in sd.items() if k in own and own[k].shape==v.shape}
            if len(m) >= 0.9*len(own): break
        assert len(m) >= 0.9*len(own), f"{key}: PHANTOM {len(m)}/{len(own)}"
        model[key].load_state_dict(m, strict=False)
        print(f"[load] {key:18} {len(m)}/{len(own)}", flush=True)
_ = [model[key].eval() for key in model]
_ = [model[key].to(DEV) for key in model]
sampler = DiffusionSampler(model.diffusion.diffusion,
                           sampler=ADPM2Sampler(),
                           sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0),
                           clamp=False)
global_phonemizer = phonemizer.backend.EspeakBackend(
    language=os.environ.get("ESPEAK_LANG","en-us"), preserve_punctuation=True, with_stress=True)

STYLE_CACHE = {}   # reference-style vectors by clip path (filled from a VOICEPACK, or on first use)
def compute_style(path):
    if path in STYLE_CACHE:
        return STYLE_CACHE[path]
    wave, sr = librosa.load(path, sr=24000)
    audio, _ = librosa.effects.trim(wave, top_db=30)
    mel_tensor = preprocess(audio).to(DEV)
    with torch.no_grad():
        ref_s = model.style_encoder(mel_tensor.unsqueeze(1))
        ref_p = model.predictor_encoder(mel_tensor.unsqueeze(1))
    STYLE_CACHE[path] = torch.cat([ref_s, ref_p], dim=1)
    return STYLE_CACHE[path]

def inference(text, ref_s, alpha=None, beta=None, diffusion_steps=None, embedding_scale=1):
    """One sentence -> waveform (unchanged behaviour): prepare() then decode_one()."""
    return decode_one(prepare(text, ref_s, alpha, beta, diffusion_steps, embedding_scale))


# DECODER_ONNX=<file from render/export_decoder_onnx.py> (4 Dec 2026): the one-sentence decoder runs in ONNX Runtime
# (CPU, or CUDA when available) instead of PyTorch. ONNX_COMPARE=1 measures its audio against the PyTorch decoder.
_ORT = None
if os.environ.get("DECODER_ONNX"):
    import onnxruntime as _ort_mod
    _prov = [x for x in ("CUDAExecutionProvider", "CPUExecutionProvider") if x in _ort_mod.get_available_providers()]
    if DEV != "cuda":
        _prov = ["CPUExecutionProvider"]
    _ORT = _ort_mod.InferenceSession(os.environ["DECODER_ONNX"], providers=_prov)
    print(f"[onnx] decoder {os.path.basename(os.environ['DECODER_ONNX'])} on {_ORT.get_providers()[0]}", flush=True)


def decode_one_torch(p):
    with torch.no_grad():
        out = model.decoder(p["asr"], p["F0"], p["N"], p["ref"])
    return out.squeeze().cpu().numpy()[..., :-50]


def decode_one(p):
    if _ORT is None:
        return decode_one_torch(p)
    f = lambda t: t.detach().float().cpu().numpy().reshape(t.shape[0] if t.dim() > 1 else 1, *t.shape[1:])
    out = _ORT.run(None, {"asr": f(p["asr"]), "F0": f(p["F0"]).reshape(1, -1), "N": f(p["N"]).reshape(1, -1),
                          "ref": f(p["ref"]).reshape(1, -1)})[0]
    return out.squeeze()[..., :-50]


# TRUE-LENGTH BATCHING (4 Dec 2026). Plain zero-padding changed the audio: the decoder's instance norms (AdaIN1d)
# took their mean/variance over the padding too, and padded activations leaked into the last frames (measured on CPU:
# log-mel distance 1.49 dB vs 0.13 dB run-to-run, sentence ends 2.3 dB quieter). During decode_batch only, every
# AdaIN1d uses each sentence's true length for its statistics, and the padded tail is zeroed after each norm and each
# residual block, so every conv sees silence past the true end, as in a single decode.
import Modules.hifigan as _hg
_VALID = {"frames": None, "Fm": None}
def _lens(L):
    return [max(1, min(L, int(round(f * L / _VALID["Fm"])))) for f in _VALID["frames"]]
def _zero_tail(y):
    if _VALID["frames"] is not None:
        for i, n in enumerate(_lens(y.shape[-1])):
            y[i, ..., n:] = 0
    return y
_adain_orig = _hg.AdaIN1d.forward
def _adain_true_length(self, x, s):
    if _VALID["frames"] is None:
        return _adain_orig(self, x, s)
    h = self.fc(s).view(s.size(0), -1, 1)
    gamma, beta = torch.chunk(h, chunks=2, dim=1)
    xn = torch.zeros_like(x)
    for i, n in enumerate(_lens(x.shape[-1])):
        xi = x[i:i + 1, :, :n]
        xn[i:i + 1, :, :n] = (xi - xi.mean(-1, keepdim=True)) / torch.sqrt(xi.var(-1, unbiased=False, keepdim=True) + self.norm.eps)
    return _zero_tail((1 + gamma) * xn + beta)
_hg.AdaIN1d.forward = _adain_true_length
import models as _md   # the prosody predictor's F0/N blocks use the same instance-norm blocks (MELODY_BATCH)
_md_adain_orig = _md.AdaIN1d.forward
def _md_adain_true_length(self, x, s):
    if _VALID["frames"] is None:
        return _md_adain_orig(self, x, s)
    return _adain_true_length(self, x, s)
_md.AdaIN1d.forward = _md_adain_true_length
for _cls in (_hg.AdainResBlk1d, _hg.AdaINResBlock1, _md.AdainResBlk1d):
    _cls._fwd_orig = _cls.forward
    _cls.forward = lambda self, x, s, _c=_cls: _zero_tail(_c._fwd_orig(self, x, s))


@torch.no_grad()
def decode_batch(ps):
    """RENDER_BATCH (4 Dec 2026, the Bible's two-phase serving: "curves sequential with per-sentence seeds + pitch
    lock, decoder batched with true lengths"). Only the decoder runs batched; everything that shapes the melody ran
    per sentence in prepare(). Inputs are zero-padded to the longest sentence in the batch (callers sort by length,
    so padding is small), each output is cut back to its own true length. The decoder's instance norms see the
    padding, so the audio is not bit-identical to decode_one(): BENCH_COMPARE=1 measures the difference."""
    B = len(ps); Fm = max(p["frames"] for p in ps); C = ps[0]["asr"].shape[1]
    asr = torch.zeros(B, C, Fm, device=DEV)
    F0 = torch.zeros(B, ps[0]["F0"].shape[-1] // ps[0]["frames"] * Fm, device=DEV)
    N = torch.zeros_like(F0)
    for i, p in enumerate(ps):
        asr[i, :, :p["frames"]] = p["asr"][0]
        F0[i, :p["F0"].shape[-1]] = p["F0"].reshape(-1)
        N[i, :p["N"].shape[-1]] = p["N"].reshape(-1)
    ref = torch.cat([p["ref"] for p in ps], dim=0)
    _VALID["frames"], _VALID["Fm"] = [p["frames"] for p in ps], Fm
    try:
        out = model.decoder(asr, F0, N, ref)
    finally:
        _VALID["frames"] = _VALID["Fm"] = None
    out = out.reshape(B, -1)
    hop = out.shape[-1] // Fm
    return [out[i, :ps[i]["frames"] * hop].cpu().numpy()[..., :-50] for i in range(B)]


@torch.no_grad()
def prepare_batch(texts, refs, seeds, alpha=None, beta=None, diffusion_steps=None, embedding_scale=1):
    """MELODY_BATCH (4 Dec 2026, Marvin: test the 24 Aug fully batched path on this voice). The melody stage for
    several sentences in one pass. Exact for padding: BERT (attention mask), the duration encoder (packed), the
    duration LSTM and the F0/N LSTM (packed here) and the F0/N blocks (true-length norms). NOT exact: the diffusion
    style transformer sees padded tokens, and its sampler draws its per-step noise for the whole batch, so each
    sentence gets a different (equally random) draw than when rendered alone. Initial noise stays per sentence
    (its own md5 seed). The pitch lock is applied afterwards, in text order, by the caller."""
    alpha = float(os.environ.get("ALPHA", 0.3)) if alpha is None else alpha
    beta = float(os.environ.get("BETA", 0.7)) if beta is None else beta
    diffusion_steps = int(os.environ.get("DSTEPS", 10)) if diffusion_steps is None else diffusion_steps
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
    toks = []
    for text in texts:
        ps = global_phonemizer.phonemize([text.strip()]); ps = " ".join(word_tokenize(ps[0]))
        t = textclenaer(ps); t.insert(0, 0); toks.append(t)
    B = len(toks); L = max(len(t) for t in toks)
    tok = torch.zeros(B, L, dtype=torch.long)
    for i, t in enumerate(toks): tok[i, :len(t)] = torch.LongTensor(t)
    tok = tok.to(DEV); il = torch.LongTensor([len(t) for t in toks]).to(DEV)
    tm = length_to_mask(il).to(DEV)
    t_en = model.text_encoder(tok, il, tm)
    bert_dur = model.bert(tok, attention_mask=(~tm).int())
    d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
    ref_s = torch.cat(refs, dim=0)
    noise = torch.cat([torch.randn((1, 256), generator=torch.Generator().manual_seed(sd)) for sd in seeds]).unsqueeze(1).to(DEV)
    torch.manual_seed(seeds[0])
    s_pred = sampler(noise=noise, embedding=bert_dur, embedding_scale=embedding_scale,
                     features=ref_s, num_steps=diffusion_steps).squeeze(1)
    s = beta * s_pred[:, 128:] + (1 - beta) * ref_s[:, 128:]
    ref = alpha * s_pred[:, :128] + (1 - alpha) * ref_s[:, :128]
    d = model.predictor.text_encoder(d_en, s, il, tm)
    lens = il.cpu()
    x, _ = model.predictor.lstm(pack_padded_sequence(d, lens, batch_first=True, enforce_sorted=False))
    x, _ = pad_packed_sequence(x, batch_first=True, total_length=d.shape[1])
    dur = torch.sigmoid(model.predictor.duration_proj(x)).sum(axis=-1)
    alns, frames = [], []
    for i in range(B):
        pd = torch.round(dur[i, :int(lens[i])] / SPEED).clamp(min=1)
        a = torch.zeros(int(lens[i]), int(pd.sum().item()))
        c = 0
        for j in range(a.size(0)):
            a[j, c:c + int(pd[j].item())] = 1; c += int(pd[j].item())
        alns.append(a); frames.append(a.size(1))
    Fm = max(frames)
    en = torch.zeros(B, d.shape[-1], Fm, device=DEV); asr = torch.zeros(B, t_en.shape[1], Fm, device=DEV)
    for i in range(B):
        a = alns[i].unsqueeze(0).to(DEV); li = int(lens[i])
        en[i, :, :frames[i]] = (d[i:i + 1, :li, :].transpose(-1, -2) @ a)[0]
        asr[i, :, :frames[i]] = (t_en[i:i + 1, :, :li] @ a)[0]
    if model_params.decoder.type == "hifigan":
        for t_ in (en, asr):
            t_[:, :, 1:] = t_[:, :, :-1].clone()
        for i in range(B):
            if frames[i] < Fm: en[i, :, frames[i]] = 0; asr[i, :, frames[i]] = 0
    y, _ = model.predictor.shared(pack_padded_sequence(en.transpose(-1, -2), torch.LongTensor(frames), batch_first=True, enforce_sorted=False))
    y, _ = pad_packed_sequence(y, batch_first=True, total_length=Fm)
    y = y.transpose(-1, -2)
    _VALID["frames"], _VALID["Fm"] = frames, Fm
    try:
        F0 = y
        for blk in model.predictor.F0: F0 = blk(F0, s)
        F0 = model.predictor.F0_proj(F0).squeeze(1)
        N = y
        for blk in model.predictor.N: N = blk(N, s)
        N = model.predictor.N_proj(N).squeeze(1)
    finally:
        _VALID["frames"] = _VALID["Fm"] = None
    r = F0.shape[-1] // Fm
    return [{"asr": asr[i:i + 1, :, :frames[i]], "F0": F0[i:i + 1, :frames[i] * r].clone(), "N": N[i:i + 1, :frames[i] * r],
             "ref": ref[i:i + 1], "frames": frames[i]} for i in range(B)]


LOCK_MODE = os.environ.get("LOCK_MODE", "all")   # all = certified (shift the whole curve) | voiced = shift F0 > 30 Hz only
#   | semitone = scale voiced frames (F0 > 30 Hz) by (target / median) ** PITCH_LOCK: the same musical step for a low male
#     voice as for a high female voice (5 Dec 2026: the Hz lock bent reader 9017 by up to 89 Hz, 5-12 semitones)
LOCK_STATS = []
def _lock_shift(F0, off, med=None):
    """Add the pitch-lock offset. The decoder's sine source treats F0 > 10 Hz as voiced (hifigan.py, voiced_threshod=10),
    so shifting the WHOLE curve up by > 10 Hz turns unvoiced frames (s, f, breaths) into a low buzzing sine; LOCK_STATS
    counts those frames per sentence (4 Dec 2026, investigating "robotic tone" on reader 9017)."""
    newly_voiced = int(((F0 <= 10.0) & (F0 + off > 10.0)).sum()); newly_unvoiced = int(((F0 > 10.0) & (F0 + off <= 10.0)).sum())
    st = 12 * np.log2(max(med + off / max(PITCH_LOCK, 1e-6), 1e-3) / med) * PITCH_LOCK if med else 0.0
    if LOCK_MODE == "semitone" and med:
        ratio = 2 ** (st / 12)
        newly_voiced, newly_unvoiced = 0, int(((F0 > 30.0) & (F0 * ratio <= 10.0)).sum())
        LOCK_STATS.append((float(med * ratio - med), newly_voiced, newly_unvoiced, int(F0.numel()), float(st)))
        return torch.where(F0 > 30.0, F0 * ratio, F0)
    LOCK_STATS.append((float(off), newly_voiced, newly_unvoiced, int(F0.numel()), float(st)))
    return F0 + off if LOCK_MODE == "all" else torch.where(F0 > 30.0, F0 + off, F0)


def apply_pitch_lock(p):
    """The certified pitch-centre lock, for prepared sentences in TEXT order (MELODY_BATCH applies it afterwards)."""
    F0 = p["F0"]; v = F0[F0 > 30.0]
    if PITCH_TARGET["hz"] is not None:
        if v.numel() > 8: p["F0"] = _lock_shift(F0, float(PITCH_LOCK * (PITCH_TARGET["hz"] - v.median())), float(v.median()))
    elif v.numel() > 8:
        PITCH_TARGET["hz"] = float(v.median())
    return p


@torch.no_grad()
def prepare(text, ref_s, alpha=None, beta=None, diffusion_steps=None, embedding_scale=1):
    alpha = float(os.environ.get("ALPHA", 0.3)) if alpha is None else alpha
    beta = float(os.environ.get("BETA", 0.7)) if beta is None else beta
    diffusion_steps = int(os.environ.get("DSTEPS", 10)) if diffusion_steps is None else diffusion_steps
    text = text.strip()
    ps = global_phonemizer.phonemize([text]); ps = word_tokenize(ps[0]); ps = " ".join(ps)
    tokens = textclenaer(ps); tokens.insert(0, 0)
    tokens = torch.LongTensor(tokens).to(DEV).unsqueeze(0)
    with torch.no_grad():
        input_lengths = torch.LongTensor([tokens.shape[-1]]).to(DEV)
        text_mask = length_to_mask(input_lengths).to(DEV)
        t_en = model.text_encoder(tokens, input_lengths, text_mask)
        bert_dur = model.bert(tokens, attention_mask=(~text_mask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
        s_pred = sampler(noise=torch.randn((1, 256)).unsqueeze(1).to(DEV),
                         embedding=bert_dur, embedding_scale=embedding_scale,
                         features=ref_s, num_steps=diffusion_steps).squeeze(1)
        s = s_pred[:, 128:]; ref = s_pred[:, :128]
        ref = alpha * ref + (1 - alpha) * ref_s[:, :128]
        s = beta * s + (1 - beta) * ref_s[:, 128:]
        d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = model.predictor.lstm(d)
        duration = model.predictor.duration_proj(x)
        duration = torch.sigmoid(duration).sum(axis=-1)
        if SPEED != 1.0: duration = duration / SPEED   # SPEED > 1 = faster speech (every phoneme shorter)
        pred_dur = torch.round(duration.squeeze()).clamp(min=1)
        _em = float(os.environ.get("ENDFIX_MULT", "0"))
        if _em > 0 and pred_dur.shape[0] > 4:
            pred_dur[-2:] = torch.round(pred_dur[-2:].float() * _em).clamp(min=1)
        pred_aln_trg = torch.zeros(input_lengths, int(pred_dur.sum().data))
        c_frame = 0
        for i in range(pred_aln_trg.size(0)):
            pred_aln_trg[i, c_frame:c_frame + int(pred_dur[i].data)] = 1
            c_frame += int(pred_dur[i].data)
        en = (d.transpose(-1, -2) @ pred_aln_trg.unsqueeze(0).to(DEV))
        if model_params.decoder.type == "hifigan":
            asr_new = torch.zeros_like(en); asr_new[:, :, 0] = en[:, :, 0]
            asr_new[:, :, 1:] = en[:, :, 0:-1]; en = asr_new
        F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
        if CORR is not None:
            _f = F0_pred.squeeze(1) if F0_pred.dim() == 3 else F0_pred
            _n = N_pred.squeeze(1) if N_pred.dim() == 3 else N_pred
            with torch.no_grad():
                _f2, _n2 = CORR(asr if 'asr' in dir() else t_en @ pred_aln_trg.unsqueeze(0).to(DEV), _f, _n)
            F0_pred, N_pred = _f2, _n2
        # PITCH-CENTRE LOCK (champion melody formula): minimise centre drift
        # BETWEEN sentences, keep the contour WITHIN. The offset (target minus
        # this sentence's median over frames > 30 Hz) is added to the whole
        # predicted curve before the decoder. PITCH_LOCK scales that offset:
        # 1 = the certified lock (calm long-form), 0 = off (each sentence keeps
        # the pitch centre the model predicted for it), in between = partial.
        if PITCH_TARGET["hz"] is not None:
            v = F0_pred[F0_pred > 30.0]
            if v.numel() > 8:
                F0_pred = _lock_shift(F0_pred, float(PITCH_LOCK * (PITCH_TARGET["hz"] - v.median())), float(v.median()))
        else:
            v = F0_pred[F0_pred > 30.0]
            if v.numel() > 8: PITCH_TARGET["hz"] = float(v.median())
        # MELODY RANGE: a fine-tune on one steady narrator predicts a narrower
        # contour than the narrator speaks (demo voice: 3.3 vs 4.4 semitones std).
        # PITCH_RANGE > 1 widens each sentence's contour around its own median,
        # in log-frequency, on voiced frames only (1 = unchanged, the default).
        if PITCH_RANGE != 1.0:
            vv = F0_pred > 30.0
            if int(vv.sum()) > 8:
                med = F0_pred[vv].median()
                F0_pred = torch.where(vv, med * (F0_pred.clamp(min=1.0) / med) ** PITCH_RANGE, F0_pred)
        # SUPPORTED ENDINGS (experimental, off unless ENDFLOOR > 0): creak lives
        # where the pitch collapses at sentence ends. Floor the final ~350 ms of
        # voiced frames at ENDFLOOR x the sentence's own voiced median; the rest
        # of the delivery is untouched.
        _ef = float(os.environ.get("ENDFLOOR", "0"))
        if _ef > 0:
            _f = F0_pred.squeeze(1) if F0_pred.dim() == 3 else F0_pred
            _vv = _f[_f > 30.0]
            if _vv.numel() > 8:
                _floor = _ef * _vv.median()
                _k = min(56, _f.shape[-1])
                _tail = _f[..., -_k:]
                _f[..., -_k:] = torch.where((_tail > 30.0) & (_tail < _floor), _floor, _tail)
                F0_pred = _f if F0_pred.dim() == 2 else _f.unsqueeze(1)
        # HELD-VOWEL JITTER (experimental, JITTER=1; no audible gain in our blind
        # test): real held vowels carry micro-wobble, predicted F0 is flat. Adds
        # ~0.5 % vibrato at 5.5 Hz + smoothed noise and a matching loudness
        # shimmer on voiced frames. Sentence-seeded, so the no-jitter twin render
        # is otherwise identical.
        if os.environ.get("JITTER") == "1":
            import hashlib as _hl
            nfr = F0_pred.shape[-1]
            tt = torch.arange(nfr, device=F0_pred.device).float() / 80.0
            ph = float(int(_hl.md5(text.encode()).hexdigest()[:6], 16) % 628) / 100.0
            g = torch.Generator(device="cpu").manual_seed(int(_hl.md5(text.encode()).hexdigest()[8:16], 16) % (2**31))
            nz = torch.randn(nfr, generator=g).to(F0_pred.device)
            nz = torch.nn.functional.avg_pool1d(nz.view(1,1,-1), 11, stride=1, padding=5).view(-1)
            mod = 1.0 + 0.005*torch.sin(2*3.14159*5.5*tt + ph) + 0.003*nz
            voiced = F0_pred > 30.0
            F0_pred = torch.where(voiced, F0_pred * mod, F0_pred)
            nmod = (1.0 + 0.010*torch.sin(2*3.14159*5.5*tt + ph + 0.8) + 0.006*nz)[:N_pred.shape[-1]]
            N_pred = N_pred * nmod
        asr = (t_en @ pred_aln_trg.unsqueeze(0).to(DEV))
        if model_params.decoder.type == "hifigan":
            asr_new = torch.zeros_like(asr); asr_new[:, :, 0] = asr[:, :, 0]
            asr_new[:, :, 1:] = asr[:, :, 0:-1]; asr = asr_new
    return {"asr": asr, "F0": F0_pred, "N": N_pred, "ref": ref.squeeze().unsqueeze(0), "frames": asr.shape[-1]}


PITCH_TARGET = {"hz": None}
PITCH_LOCK = float(os.environ.get("PITCH_LOCK", "1"))
PITCH_RANGE = float(os.environ.get("PITCH_RANGE", "1"))
CORR = None
if os.environ.get("CORRECTOR"):
    sys.path.insert(0, os.path.expanduser("~"))
    from corrector_model import Corrector as _Corrector
    CORR = _Corrector().to(DEV)
    CORR.load_state_dict(torch.load(os.environ["CORRECTOR"], map_location="cpu"))
    CORR.eval()
    print("[corrector] loaded", flush=True)

import re, shutil, hashlib
SESSION = open(os.path.expanduser(os.environ.get("SESSION_TXT", "~/long_session.txt"))).read().strip()
SPEED = float(os.environ.get("SPEED", "1"))   # 1 = as trained; 1.1 = 10 % faster; 0.9 = slower
# PAUSE TAGS (5 Dec 2026): "[pause]" (GAP_CUE_S) or "[pause 2.5s]" anywhere in the text = exactly that much silence
# there (it replaces the normal gap after the sentence before it). A line that is only "Pause." still works.
_ptag = re.compile(r"\[\s*pause(?:\s+([0-9]*\.?[0-9]+)\s*s?)?\s*\]", re.I)
sents = []
_last = 0
for _m in list(_ptag.finditer(SESSION)) + [None]:
    _chunk = SESSION[_last:_m.start() if _m else len(SESSION)]
    sents += [x.strip() for x in re.split(r"(?<=[.!?])\s+", _chunk) if x.strip()]
    if _m:
        sents.append("\x00PAUSE " + (_m.group(1) or os.environ.get("GAP_CUE_S", "6.0"))); _last = _m.end()
print(f"[session] {len(SESSION)} chars -> {len(sents)} sentences", flush=True)

# VOICEPACK (4 Dec 2026): every reference style computed once and saved with the texts, like Kokoro's voice files.
# The renderer then reads no reference audio at runtime (faster, and a release needs no clips). The vectors are the
# same ones compute_style() returns, so the sound does not change. VOICEPACK=<file>: load it if it exists, otherwise
# build it from METADATA + CLIPS_DIR (+ REF_PREFIX) and save it there.
def toks(t): return set(re.findall(r"[a-z']+", t.lower()))
CL = os.path.expanduser(os.environ.get("CLIPS_DIR", "~/work/originals"))
VOICEPACK = os.path.expanduser(os.environ.get("VOICEPACK", ""))
_vp = torch.load(VOICEPACK, map_location="cpu") if VOICEPACK and os.path.exists(VOICEPACK) else None
if _vp is not None:
    corpus = [(os.path.join(CL, n), t) for n, t in _vp["texts"].items()]
    STYLE_CACHE.update({os.path.join(CL, n): v.to(DEV) for n, v in _vp["styles"].items()})
    print(f"[voicepack] {os.path.basename(VOICEPACK)}: {len(corpus)} reference styles, no audio needed", flush=True)
else:
    rows = json.load(open(os.path.expanduser(os.environ.get("METADATA", "~/work/metadata.json"))))
    corpus = [(os.path.join(CL, r["clip"]), r["text"]) for r in rows
              if os.path.exists(os.path.join(CL, r["clip"]))]
    _rp = os.environ.get("REF_PREFIX", "")
    if _rp:
        _pref = tuple(q.strip() for q in _rp.split(",") if q.strip())
        corpus = [(p, t) for p, t in corpus if os.path.basename(p).startswith(_pref)]
    print(f"[refs] prefixes={_rp or 'ALL'} -> {len(corpus)} reference clips", flush=True)
ctoks = [(p, toks(t)) for p, t in corpus]

# global anchor style: the longest reference clip (stable identity + centre)
if _vp is not None:
    anchor_path = os.path.join(CL, _vp["anchor"])
else:
    anchor_path = max(corpus, key=lambda x: os.path.getsize(x[0]))[0]
if os.environ.get("ANCHOR_CLIP"):   # experimental (2 Dec 2026, not in the records): an anchor chosen by measurement
    anchor_path = os.path.join(CL, os.environ["ANCHOR_CLIP"])
    if anchor_path not in STYLE_CACHE and not os.path.exists(anchor_path):
        sys.exit(f"ANCHOR_CLIP not found: {anchor_path}")
ANCHOR = compute_style(anchor_path)
if VOICEPACK and _vp is None:
    _tv = time.time()
    for _p, _t in corpus:
        compute_style(_p)
    torch.save({"styles": {os.path.basename(k): v.cpu() for k, v in STYLE_CACHE.items()},
                "texts": {os.path.basename(_p): _t for _p, _t in corpus}, "anchor": os.path.basename(anchor_path),
                "made": time.strftime("%Y-%m-%d"), "note": "Komodo voicepack: reference styles + texts"}, VOICEPACK)
    print(f"[voicepack] built {VOICEPACK}: {len(corpus)} styles in {time.time() - _tv:.0f}s, "
          f"{os.path.getsize(VOICEPACK) / 1e6:.1f} MB", flush=True)
print(f"[anchor] {os.path.basename(anchor_path)}", flush=True)
_SMOOTH = {}
def sentence_ref(text):
    """Reference style for one sentence (STYLEMODE=matched is the certified mode).

    Use it on a FINE-TUNED model. There the identity lives in the weights, so
    swapping the reference style per sentence only varies the melody. In
    zero-shot use the reference style IS the identity, and per-sentence
    switching audibly changes who is speaking from sentence to sentence.

    FIXED_STYLE=1 -> one style for the whole session (identity locked).
    MIX_REF/MIX   -> blend a second reference into the identity at a fixed
                     ratio (a stable voice that is neither source)."""
    if os.environ.get("FIXED_STYLE", "0") == "1":
        return FIXED
    st = toks(text)
    best, score = anchor_path, -1.0
    for p, ct in ctoks:
        sc = len(st & ct) / (len(st | ct) + 1e-9)
        if sc > score: best, score = p, sc
    if best not in STYLE_CACHE: STYLE_CACHE[best] = compute_style(best)
    _mode = os.environ.get("STYLEMODE", "matched")
    if _mode == "fixed":
        return ANCHOR
    if _mode == "smooth":
        # each sentence inherits 70 % of the previous sentence's style and 30 % of
        # a fresh match (local continuity; tested as a null, not the certified mode)
        cur = 0.5 * STYLE_CACHE[best] + 0.5 * ANCHOR
        prev = _SMOOTH.get("s")
        out = cur if prev is None else 0.7 * prev + 0.3 * cur
        _SMOOTH["s"] = out
        return out
    if _mode == "glue":
        # REJECTED BY EAR (recombines halves): identity half pinned to the anchor,
        # melody half flows 70 % previous / 30 % fresh match
        _pm = 0.5 * STYLE_CACHE[best][:, 128:] + 0.5 * ANCHOR[:, 128:]
        _prev = _SMOOTH.get("p")
        _p = _pm if _prev is None else 0.7 * _prev + 0.3 * _pm
        _SMOOTH["p"] = _p
        return torch.cat([ANCHOR[:, :128], _p], dim=1)
    if _mode == "split":
        # REJECTED BY EAR (recombines halves): identity half locked to the anchor,
        # melody half text-matched
        _pros = 0.5 * STYLE_CACHE[best][:, 128:] + 0.5 * ANCHOR[:, 128:]
        return torch.cat([ANCHOR[:, :128], _pros], dim=1)
    _aw = float(os.environ.get("ANCHOR_W", "0.5"))
    return (1.0 - _aw) * STYLE_CACHE[best] + _aw * ANCHOR

FIXED = ANCHOR
_mr = os.environ.get("MIX_REF", "")
if _mr and os.path.exists(_mr):
    _m = float(os.environ.get("MIX", "0.5"))
    FIXED = (1.0 - _m) * ANCHOR + _m * compute_style(_mr)
    print(f"[identity] blended {_m:.2f} toward {os.path.basename(_mr)} -> a voice that is neither", flush=True)
elif os.environ.get("FIXED_STYLE", "0") == "1":
    print("[identity] locked to the single anchor style", flush=True)

SR = 24000
import re as _re
GAP_SENT = int(float(os.environ.get("GAP_SENT_S", "2.0")) * SR)     # between sentences
GAP_CUE = int(float(os.environ.get("GAP_CUE_S", "6.0")) * SR)      # after a breathing cue, and for "Pause." lines
GAP_OPEN = int(float(os.environ.get("GAP_OPEN_S", "3.0")) * SR)     # after the first sentence
_cue = _re.compile(r"(?i)\b(breathe|breath|inhale|exhale)\b")
_wu = "Let us begin this practice together now."
torch.manual_seed(int(hashlib.md5(_wu.encode()).hexdigest()[:8], 16))
_ = inference(_wu, sentence_ref(_wu))   # sacrificial sentence zero — discarded
PITCH_TARGET["hz"] = None               # first REAL sentence sets the pitch centre
print("[warmup] sentence zero rendered and discarded", flush=True)
RENDER_BATCH = int(os.environ.get("RENDER_BATCH", "1"))   # 1 = sentence by sentence (the certified path)
def _sync():
    if DEV == "cuda": torch.cuda.synchronize()
def _fade(wav):
    wav = np.asarray(wav, dtype=np.float32).copy()
    _fi = min(int(0.005 * SR), len(wav) // 4)
    _fo = min(int(0.100 * SR), len(wav) // 3)
    if _fi > 4: wav[:_fi] *= np.linspace(0, 1, _fi)
    if _fo > 4: wav[-_fo:] *= np.linspace(1, 0, _fo)
    return wav

MELODY_BATCH = int(os.environ.get("MELODY_BATCH", "1"))   # >1: the melody stage batched too (MELODY_BATCH sentences)
if MELODY_BATCH > 1 and RENDER_BATCH <= 1:
    RENDER_BATCH = MELODY_BATCH
mb_items = []
spoken = []
_sync()
pieces, speech_idx, prepared, t0 = [], [], [], time.time()
first = True
for i, sent in enumerate(sents):
    if sent.startswith("\x00PAUSE "):   # a [pause] tag: replace the gap after the previous sentence
        _z = np.zeros(int(float(sent.split()[1]) * SR), dtype=np.float32)
        if pieces and pieces[-1] is not None and not np.any(pieces[-1]): pieces[-1] = _z
        else: pieces.append(_z)
        continue
    if _re.fullmatch(r"(?i)pause[.!]?", sent.strip()):
        pieces.append(np.zeros(GAP_CUE, dtype=np.float32)); continue
    torch.manual_seed(int(hashlib.md5(sent.encode()).hexdigest()[:8], 16))
    ref = sentence_ref(sent)
    if MELODY_BATCH > 1:   # melody stage later, in batches; remember the sentence, its seed and its reference
        mb_items.append((sent, int(hashlib.md5(sent.encode()).hexdigest()[:8], 16), ref)); prepared.append(None)
        wav = None
    elif RENDER_BATCH <= 1:
        _pp = prepare(sent, ref, embedding_scale=float(os.environ.get("ESCALE", "1")))
        if os.environ.get("ONNX_COMPARE") == "1": prepared.append(_pp)
        wav = _fade(decode_one(_pp))
    else:   # phase 1: everything that shapes the melody, per sentence, in order (seeds, references, pitch lock)
        prepared.append(prepare(sent, ref, embedding_scale=float(os.environ.get("ESCALE", "1"))))
        wav = None
    speech_idx.append(len(pieces)); pieces.append(wav); spoken.append(sent)
    if first: gap = GAP_OPEN; first = False
    elif _cue.search(sent): gap = GAP_CUE
    else: gap = GAP_SENT
    pieces.append(np.zeros(gap, dtype=np.float32))
    if (i + 1) % 20 == 0: print(f"  {i+1}/{len(sents)} sentences", flush=True)

if MELODY_BATCH > 1:   # melody stage in batches of similar text length, then the pitch lock in text order
    order = sorted(range(len(mb_items)), key=lambda k: len(mb_items[k][0]))
    for b in range(0, len(order), MELODY_BATCH):
        ks = order[b:b + MELODY_BATCH]
        for k, pp in zip(ks, prepare_batch([mb_items[k][0] for k in ks], [mb_items[k][2] for k in ks],
                                           [mb_items[k][1] for k in ks], embedding_scale=float(os.environ.get("ESCALE", "1")))):
            prepared[k] = pp
    for k in range(len(prepared)):
        prepared[k] = apply_pitch_lock(prepared[k])

if LOCK_STATS:
    _o = np.array([x[0] for x in LOCK_STATS]); _nv = sum(x[1] for x in LOCK_STATS); _nu = sum(x[2] for x in LOCK_STATS)
    _fr = sum(x[3] for x in LOCK_STATS); _sv = sum(1 for x in LOCK_STATS if x[1] > 0)
    print(f"[lock] mode={LOCK_MODE} sentences shifted {len(LOCK_STATS)} | offset Hz: median {np.median(_o):+.1f}, "
          f"range {_o.min():+.1f}..{_o.max():+.1f}, |offset|>10 Hz in {int((np.abs(_o) > 10).sum())} | unvoiced frames "
          f"pushed above the 10 Hz voicing line: {_nv} ({100 * _nv / _fr:.2f}% of frames) in {_sv} sentences | voiced "
          f"frames pushed below it: {_nu} | shift in semitones: median |{np.median(np.abs([x[4] for x in LOCK_STATS])):.1f}|, "
          f"max |{np.max(np.abs([x[4] for x in LOCK_STATS])):.1f}|", flush=True)
if os.environ.get("LOCK_DIAG_ONLY") == "1":
    print("LOCK_DIAG_DONE", flush=True); sys.exit(0)

raw = {}
if RENDER_BATCH > 1:   # phase 2: the decoder in batches of similar length
    _sync(); t1 = time.time()
    order = sorted(range(len(prepared)), key=lambda k: prepared[k]["frames"])
    for b in range(0, len(order), RENDER_BATCH):
        ks = order[b:b + RENDER_BATCH]
        for k, w in zip(ks, decode_batch([prepared[k] for k in ks])):
            raw[k] = w
            pieces[speech_idx[k]] = _fade(w)
    _sync(); t2 = time.time()
    print(f"[batch] RENDER_BATCH={RENDER_BATCH} MELODY_BATCH={MELODY_BATCH}: phase 1 (melody) {t1 - t0:.1f}s | "
          f"phase 2 (decoder, batched) {t2 - t1:.1f}s", flush=True)

_sync()
au = np.concatenate(pieces)
wall = time.time() - t0
if LOCK_STATS and os.environ.get("LOCK_TIMES") == "1":   # where the lock shifted most (stats[j] = spoken sentence j+1)
    _starts = np.cumsum([0] + [len(x) for x in pieces])[:-1] / SR
    _big = sorted(range(len(LOCK_STATS)), key=lambda j: -abs(LOCK_STATS[j][0]))[:12]
    for j in sorted(_big):
        k = j + 1
        if k < len(speech_idx):
            t = _starts[speech_idx[k]]
            print(f"[lock-time] {int(t // 60)}:{int(t % 60):02d}  shift {LOCK_STATS[j][0]:+.0f} Hz  \"{spoken[k][:60]}\"", flush=True)
pk = np.abs(au).max()
if pk > 0.99: au = au * 0.99 / pk
sf.write(f"{OUT}/session.wav", au, SR)
print(f"[session] {len(au)/SR:.1f}s audio in {wall:.1f}s = {len(au)/SR/wall:.0f}x realtime", flush=True)
print(f"SPEED_JSON {json.dumps({'device': DEV, 'decoder': 'onnx' if _ORT is not None else 'torch', 'melody_batch': MELODY_BATCH, 'gpu': torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu', 'threads': torch.get_num_threads(), 'batch': RENDER_BATCH, 'sentences': len(speech_idx), 'audio_s': round(len(au) / SR, 2), 'wall_s': round(wall, 3), 'xrt': round(len(au) / SR / wall, 1), 'speech_s': round(sum(len(pieces[j]) for j in speech_idx) / SR, 2), 'speech_xrt': round(sum(len(pieces[j]) for j in speech_idx) / SR / wall, 1)})}", flush=True)

# BENCH_COMPARE=1 (with RENDER_BATCH > 1): decode every sentence again one by one from the SAME prepared inputs and
# measure how far the batched audio is from it (the only part batching changes). Also times the sequential decoder,
# so one run gives both speeds on the same melody.
if _ORT is not None and os.environ.get("ONNX_COMPARE") == "1":
    # same prepared sentences through the PyTorch decoder (timed) and again (baseline), compared on log-mel spectrograms
    _sync(); t3 = time.time()
    tor = [decode_one_torch(p) for p in prepared]
    _sync(); t4 = time.time()
    tor2 = [decode_one_torch(p) for p in prepared]
    onx = [decode_one(p) for p in prepared]
    def _lm(x):
        return 10 * np.log10(librosa.feature.melspectrogram(y=np.asarray(x, dtype=np.float32), sr=SR, n_fft=1024, hop_length=256, n_mels=80) + 1e-8)
    def _d(x, y):
        n = min(len(x), len(y)); return float(np.mean(np.abs(_lm(x[:n]) - _lm(y[:n]))))
    d_on = [_d(o, t) for o, t in zip(onx, tor)]; d_base = [_d(t2, t) for t2, t in zip(tor2, tor)]
    tor_wall = t4 - t3
    print(f"[onnx-compare] PyTorch decoder for the same sentences {tor_wall:.1f}s (ONNX session total above) | log-mel "
          f"distance to PyTorch, median: onnx {np.median(d_on):.2f} dB vs PyTorch-again {np.median(d_base):.2f} dB "
          f"(worst {max(d_on):.2f} vs {max(d_base):.2f})", flush=True)
    print(f"ONNX_JSON {json.dumps({'torch_decoder_s': round(tor_wall, 2), 'mel_onnx_db': round(float(np.median(d_on)), 2), 'mel_torch_again_db': round(float(np.median(d_base)), 2), 'mel_onnx_worst_db': round(float(max(d_on)), 2), 'mel_torch_again_worst_db': round(float(max(d_base)), 2)})}", flush=True)

if MELODY_BATCH > 1 and os.environ.get("BENCH_COMPARE") == "1":
    # The reference = the certified sentence-by-sentence render of the same session (own seeds, pitch lock).
    # Melody draws differ by design here, so compare the melody (pitch centre, length) and keep both files for the ear.
    PITCH_TARGET["hz"] = None
    _sync(); t3 = time.time()
    seq_p, single = [], []
    for sent, seed, ref in mb_items:
        torch.manual_seed(seed)
        pp = prepare(sent, ref, embedding_scale=float(os.environ.get("ESCALE", "1"))); seq_p.append(pp)
        single.append(decode_one(pp))
    _sync(); t4 = time.time()
    def _st(p):
        v = p["F0"][p["F0"] > 30.0]
        return 12 * np.log2(float(v.median())) if v.numel() > 8 else None
    dst = [abs(_st(a) - _st(b)) for a, b in zip(prepared, seq_p) if _st(a) is not None and _st(b) is not None]
    dlen = [a["frames"] / b["frames"] for a, b in zip(prepared, seq_p)]
    seq_wall = t4 - t3
    print(f"[compare] certified one-by-one render {seq_wall:.1f}s = {len(au) / SR / seq_wall:.0f}x realtime | "
          f"batched melody vs one-by-one, per sentence: pitch centre |diff| median {np.median(dst):.2f} st (max "
          f"{max(dst):.2f}), length ratio median {np.median(dlen):.3f} (range {min(dlen):.2f}-{max(dlen):.2f})", flush=True)
    print(f"COMPARE_JSON {json.dumps({'seq_wall_s': round(seq_wall, 3), 'seq_xrt': round(len(au) / SR / seq_wall, 1), 'pitch_diff_st_median': round(float(np.median(dst)), 2), 'pitch_diff_st_max': round(float(max(dst)), 2), 'len_ratio_median': round(float(np.median(dlen)), 3), 'len_ratio_min': round(float(min(dlen)), 3), 'len_ratio_max': round(float(max(dlen)), 3)})}", flush=True)
    sf.write(f"{OUT}/session_one_by_one_certified.wav", np.concatenate(
        [(_fade(single[speech_idx.index(j)]) if j in speech_idx else pieces[j]) for j in range(len(pieces))]), SR)
elif RENDER_BATCH > 1 and os.environ.get("BENCH_COMPARE") == "1":
    _sync(); t3 = time.time()
    single = [decode_one(p) for p in prepared]
    _sync(); t4 = time.time()
    # The decoder draws random noise and a random sine phase on every call, so two single decodes of the same
    # sentence already differ: decode everything a SECOND time as the baseline, and compare log-mel spectrograms
    # (what the ear follows) rather than waveforms.
    single2 = [decode_one(p) for p in prepared]
    def _lm(x):
        return 10 * np.log10(librosa.feature.melspectrogram(y=x, sr=SR, n_fft=1024, hop_length=256, n_mels=80) + 1e-8)
    def _cmp(x, y):
        n = min(len(x), len(y)); x, y = x[:n], y[:n]; t = int(0.3 * SR)
        mel = float(np.mean(np.abs(_lm(x) - _lm(y))))
        e = 20 * np.log10((np.sqrt((x[-t:] ** 2).mean()) + 1e-9) / (np.sqrt((y[-t:] ** 2).mean()) + 1e-9))
        return mel, e
    bat = [_cmp(raw[k], single[k]) for k in range(len(single))]
    base = [_cmp(single2[k], single[k]) for k in range(len(single))]
    snrs = [m for m, _ in bat]; edge = [e for _, e in bat]
    bsn = [m for m, _ in base]; bed = [e for _, e in base]
    seq_wall = (t1 - t0) + (t4 - t3)
    print(f"[compare] sequential decoder {t4 - t3:.1f}s -> whole session sequential {seq_wall:.1f}s = "
          f"{len(au) / SR / seq_wall:.0f}x realtime | log-mel distance to a single decode, median: batched "
          f"{np.median(snrs):.2f} dB vs single-again {np.median(bsn):.2f} dB (worst {max(snrs):.2f} vs {max(bsn):.2f}) | "
          f"last 0.3 s level: batched {np.median(edge):+.2f} dB vs single-again {np.median(bed):+.2f} dB", flush=True)
    print(f"COMPARE_JSON {json.dumps({'seq_wall_s': round(seq_wall, 3), 'seq_xrt': round(len(au) / SR / seq_wall, 1), 'mel_batched_db': round(float(np.median(snrs)), 2), 'mel_single_again_db': round(float(np.median(bsn)), 2), 'mel_batched_worst_db': round(float(max(snrs)), 2), 'mel_single_again_worst_db': round(float(max(bsn)), 2), 'edge_batched_db': round(float(np.median(edge)), 2), 'edge_single_again_db': round(float(np.median(bed)), 2)})}", flush=True)
    sf.write(f"{OUT}/session_sequential_decoder.wav", np.concatenate(
        [(_fade(single[speech_idx.index(j)]) if j in speech_idx else pieces[j]) for j in range(len(pieces))]), SR)

# per-sentence pitch-centre drift report (the champion metric)
import librosa
meds = []
for w in [pieces[j] for j in speech_idx[:40]]:
    if len(w) < SR // 2: continue
    f0 = librosa.yin(w, fmin=80, fmax=400, sr=SR)
    f0 = f0[(f0 > 80) & (f0 < 400)]
    if f0.size > 20: meds.append(float(np.median(f0)))
if len(meds) > 3:
    print(f"[melody] sentence-centre drift {np.std(meds):.2f} Hz | centres {min(meds):.0f}-{max(meds):.0f} Hz", flush=True)
if os.path.exists(anchor_path): shutil.copy(anchor_path, f"{OUT}/ANCHOR_REFERENCE.wav")
print("SESSION_DONE", flush=True)
