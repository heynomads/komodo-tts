#!/usr/bin/env python3
"""EAR LADDER: objective checks for a render, in the order that matters.

Why: hand-rolled spectral statistics (sharpness, high-frequency energy in quiet
frames) measure texture only. They once rated a series of renders as improving
while a broken alignment had scrambled the words; the human listener caught it
every time, the numbers never did. So intelligibility comes first.

RUNGS (cheapest / most decisive first):
  1. INTELLIGIBILITY  Whisper-transcribe the render and compare with the
                      reference transcript (or the paired real clip's).
                      WER catches garbled content. THIS IS THE GATE.
  2. PAIRED ACOUSTICS for copy-synthesis / paired renders: mel-L1, mel-cepstral
                      distortion, F0 correlation, voiced/unvoiced agreement.
  3. TEXTURE          old sharpness / quiet-frame-HF stats. Informational only;
                      never let them override rung 1.

A pass here means "worth a human's time", never "good". Metrics on this class
of model have repeatedly disagreed with blind listening (docs/FINDINGS.md).

Usage:
  python gates/ear.py --ref real.wav --hyp render.wav [--text "ground truth"] [--language en]
  python gates/ear.py --pairs a_real.wav=a_gen.wav b_real.wav=b_gen.wav
Needs: openai-whisper, librosa, scipy, soundfile.
"""
import argparse, os, sys, glob, json, warnings
import numpy as np
warnings.filterwarnings("ignore")

# ---------- lazy heavy imports ----------
_WH = {}
def whisper_model(size="small"):
    if size not in _WH:
        import whisper
        _WH[size] = whisper.load_model(size)
    return _WH[size]

LANG = {"code": "en"}

def transcribe(path, size="small"):
    m = whisper_model(size)
    r = m.transcribe(path, language=LANG["code"], fp16=False)
    return r["text"].strip()

# ---------- text normalization + WER ----------
def norm_text(s):
    import re
    s = s.lower()
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return " ".join(s.split())

def wer(ref, hyp):
    r, h = norm_text(ref).split(), norm_text(hyp).split()
    if not r: return (1.0 if h else 0.0), 0, 0
    d = np.zeros((len(r)+1, len(h)+1), dtype=np.int32)
    d[:,0] = np.arange(len(r)+1); d[0,:] = np.arange(len(h)+1)
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i,j] = min(d[i-1,j]+1, d[i,j-1]+1, d[i-1,j-1] + (r[i-1]!=h[j-1]))
    return d[len(r),len(h)]/len(r), d[len(r),len(h)], len(r)

# ---------- audio ----------
def load(path, sr=24000):
    import soundfile as sf, librosa
    y, s = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if s != sr: y = librosa.resample(y, orig_sr=s, target_sr=sr)
    return y.astype(np.float32)

def loud_rms(y, n=1024, hop=256):
    w = np.hanning(n)
    f = np.array([np.sqrt(np.mean((y[i:i+n]*w)**2)) for i in range(0, max(1,len(y)-n), hop)])
    if len(f)==0: return 1e-9
    return float(np.mean(f[f >= np.percentile(f, 50)]) + 1e-9)

def level_match(y, ref):
    return y * (loud_rms(ref)/loud_rms(y))

def logmel(y, sr=24000, n_mels=80, n_fft=1024, hop=256):
    import librosa
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop)
    return np.log(S + 1e-5)

def mcd(ref, hyp, sr=24000):
    """Mel-cepstral distortion (dB) — classic paired TTS metric.
    NOTE: computed from log-mel cepstra (DCT of natural-log mel) so the standard
    MCD constant applies. Using librosa's dB-scaled MFCC here inflates values ~40x.
    Typical good synthesis ~4-6 dB; >8 dB is acoustically far."""
    import librosa
    from scipy.fftpack import dct
    def cep(y):
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=80, n_fft=1024, hop_length=256)
        return dct(np.log(S + 1e-9), axis=0, type=2, norm="ortho")[1:25]
    a, b = cep(ref), cep(hyp)
    T = min(a.shape[1], b.shape[1]); a, b = a[:,:T], b[:,:T]
    return float((10/np.log(10))*np.sqrt(2)*np.mean(np.sqrt(((a-b)**2).sum(0))))

def f0_track(y, sr=24000):
    import librosa
    f0, vflag, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr, frame_length=1024, hop_length=256)
    f0 = np.nan_to_num(f0); return f0, np.nan_to_num(vflag).astype(float)

def prosody(ref, hyp, sr=24000):
    fr, vr = f0_track(ref, sr); fh, vh = f0_track(hyp, sr)
    T = min(len(fr), len(fh)); fr, vr, fh, vh = fr[:T], vr[:T], fh[:T], vh[:T]
    both = (vr>0.5) & (vh>0.5)
    corr = float(np.corrcoef(fr[both], fh[both])[0,1]) if both.sum() > 10 else float("nan")
    vuv_agree = float((( vr>0.5)==(vh>0.5)).mean())
    return corr, vuv_agree

def texture(y):
    """OLD metrics — texture only. Informational; never a gate."""
    m = logmel(y)
    sharp = float(np.abs(np.diff(m, axis=0)).mean())
    n=1024; hop=256; w=np.hanning(n)
    S = np.array([np.abs(np.fft.rfft(y[i:i+n]*w)) for i in range(0, max(1,len(y)-n), hop)])
    if len(S)==0: return sharp, 0.0
    fr = np.fft.rfftfreq(n, 1/24000); hi = (fr>=5000)&(fr<=12000)
    fe = S.sum(1); loud = S[fe>=np.percentile(fe,50)]; quiet = S[fe<=np.percentile(fe,20)]
    sc = 1.0/(np.sqrt((loud**2).mean())+1e-9)
    return sharp, float(np.sqrt((quiet[:,hi]**2).mean())*sc)

# ---------- main evaluation ----------
def evaluate(ref_path, hyp_path, text=None, wsize="small"):
    ref, hyp = load(ref_path), load(hyp_path)
    hyp = level_match(hyp, ref)
    out = {"ref": os.path.basename(ref_path), "hyp": os.path.basename(hyp_path)}

    # RUNG 1 — intelligibility (THE GATE)
    t_ref = text if text else transcribe(ref_path, wsize)
    t_hyp = transcribe(hyp_path, wsize)
    w, ned, nw = wer(t_ref, t_hyp)
    out.update(text_ref=t_ref, text_hyp=t_hyp, wer=round(float(w),3), n_words=nw)

    # RUNG 2 — paired acoustics
    mr, mh = logmel(ref), logmel(hyp)
    T = min(mr.shape[1], mh.shape[1])
    out["mel_l1"] = round(float(np.abs(mr[:,:T]-mh[:,:T]).mean()), 3)
    out["mcd_db"] = round(mcd(ref, hyp), 2)
    c, v = prosody(ref, hyp)
    out["f0_corr"] = None if np.isnan(c) else round(c,3)
    out["vuv_agree"] = round(v,3)

    # RUNG 3 — texture (informational only)
    sr_, hf_r = texture(ref); sh_, hf_h = texture(hyp)
    out["sharp_pct_of_ref"] = round(100*sh_/max(sr_,1e-9))
    out["hf_quiet_ref"], out["hf_quiet_hyp"] = round(hf_r,4), round(hf_h,4)

    # verdict — rung 1 dominates
    if w > 0.5:   out["verdict"] = "BROKEN (content scrambled)"
    elif w > 0.25: out["verdict"] = "BAD (many words wrong)"
    elif w > 0.10: out["verdict"] = "SUSPECT (some words wrong)"
    elif out["mcd_db"] > 8: out["verdict"] = "INTELLIGIBLE but acoustically far"
    else: out["verdict"] = "PASSES OBJECTIVE GATE -> send to human ear"
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref"); ap.add_argument("--hyp"); ap.add_argument("--text")
    ap.add_argument("--pairs", nargs="*", help="real.wav=gen.wav ...")
    ap.add_argument("--whisper", default="small")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--language", default="en")
    a = ap.parse_args()
    LANG["code"] = a.language

    pairs = []
    if a.ref and a.hyp: pairs.append((a.ref, a.hyp, a.text))
    for p in (a.pairs or []):
        r, h = p.split("=", 1); pairs.append((r, h, None))
    if not pairs: ap.error("need --ref/--hyp or --pairs")

    rows = [evaluate(r, h, t, a.whisper) for r, h, t in pairs]
    if a.json:
        print(json.dumps(rows, indent=1)); return
    print(f"\n{'pair':28}{'WER':>7}{'MCD dB':>8}{'melL1':>7}{'F0r':>7}{'VUV':>6}  verdict")
    print("-"*100)
    for r in rows:
        f0 = "  n/a" if r["f0_corr"] is None else f"{r['f0_corr']:5.2f}"
        print(f"{r['hyp'][:27]:28}{r['wer']:7.2f}{r['mcd_db']:8.2f}{r['mel_l1']:7.2f}{f0:>7}{r['vuv_agree']:6.2f}  {r['verdict']}")
    print("\n--- transcripts ---")
    for r in rows:
        print(f"[{r['hyp']}]\n   REF: {r['text_ref'][:110]}\n   HYP: {r['text_hyp'][:110]}")

if __name__ == "__main__":
    main()
