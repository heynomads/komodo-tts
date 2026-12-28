# KokoroVocosHead: a decoder without an oscillator (Kokoro track)

The default English engine (official StyleTTS2-LibriTTS weights) does not
need this: its clones were clean when their sources were (`docs/FINDINGS.md`
§7). The head exists for the Kokoro track. († = measured on internal voices;
see the README.)

## The problem: Kokoro's faint buzz

Kokoro's decoder is an iSTFTNet with an NSF-style harmonic source: it builds
a sine excitation from the predicted pitch curve. Stock Kokoro-82M voices
carry a faint electrical buzz on headphones, loudest in quiet passages and at
sentence ends. The official StyleTTS2-LibriTTS weights, with the same
architecture and the same decoder code, do not, so the buzz lives in the
Kokoro weights lineage (Kokoro was trained partly on synthetic speech), not
in the architecture.

We first blamed the voiced/unvoiced switch (a tiny predicted pitch in quiet
frames turning the sine on). **That explanation is retracted**: the switch's
live threshold is 10 Hz, not the 0 its default parameter suggests (the
decoder passes `voiced_threshod=10` through a misspelled keyword), and on the
StyleTTS2 side forcing quiet frames unvoiced changed a render by 0.00 % †.
Whatever the exact path, the head removes the oscillator entirely.

How we know it is the engine and not our recipe:

- **Self-clone control.** Cloning one of Kokoro's own stock voices through
  our pipeline reproduced that voice's buzz level almost exactly (our
  autocorrelation measure: 0.47–0.54 per epoch against 0.53 for the public
  stock voice), and the listener confirmed the stock voice itself has a faint
  sentence-end buzz. The pipeline clones at the engine's floor; synthetic
  training data and too little data amplify it.
- **Post-processing cannot reach it.** A Vocos round-trip of Kokoro output
  left the buzz unchanged — it lives in the mel magnitude, and Vocos only
  rebuilds phase.
- **Decoder fine-tuning did not fix it.** All four cells of real-vs-predicted
  features × reconstruction-vs-GAN loss failed (voice collapse, broadband
  hiss, buzz, buzz), and swapping iSTFTNet for a warm-started HiFi-GAN kept
  the buzz (both import the same sine source).

So we replaced the decoder with one that has no oscillator.

## The head (`vocoder_head/kvhead.py`)

```
asr  [B,512,T/2] ─┐  (upsampled x2)
f0   [B,T]   /400 ├─► Conv1d(514→512, k7) ─► LayerNorm ─► 8 × [ FiLM(style) ─► ConvNeXt ]
n    [B,T]        ┘                                         ─► LayerNorm ─► ISTFT head (n_fft 1200, hop 300) ─► 24 kHz
style [B,128] ─► Linear ─► per-layer scale/shift (FiLM)
```

- Same four inputs as Kokoro's decoder, so it drops in at the decoder call.
- Predicts STFT coefficients; pitch is only a conditioning feature. ~16 M
  parameters (ConvNeXt blocks and ISTFT head from Vocos, MIT).
- Its style comes from **its own** style encoder, trained jointly from the
  mel. Never feed it style vectors from the TTS model's encoders — that is a
  different space.
- The forward is version-tagged (`FORWARD_VERSION = "legacy"`: `f0/400`, raw
  `n`). We once edited the forward in place (per-utterance normalisation of
  f0/n) and silently broke every checkpoint trained before the edit. Never
  edit a forward; add a new class and store the tag in every checkpoint.

## Training, in three steps

**1. Universal head on real speech** (`prep_libritts.py` → `dump_features.py`
→ `train_head_gan.py`). 4,629 LibriTTS-R dev-clean clips; features extracted
through exactly the ground-truth path of the training code (aligner +
monotonic alignment → text features; JDC → F0; log-norm → energy), using the
16 kHz-default mel basis everything else in the stack was trained on. Vocos
GAN recipe: mel loss ×45, multi-period and multi-resolution discriminators,
feature matching ×2; random 3/5-tap smoothing of the conditioning curves;
fp32. ~1.34 it/s at batch 24 on an L40S; the universal checkpoint is step
50,000. First listen, 80 s montage: the buzz was gone and it sounded very
close to real recordings, if slightly monotone.

**2. Dialect exposure** (`train_head_marriage.py`). At render time the head
receives curves *predicted* by a prosody model — smoother and offset compared
with curves extracted from real audio. A head trained only on extracted
curves failed on live ones, and no inference-time adapter fixed it (affine
remaps and per-utterance normalisation both sounded broken).
The fix has to happen in training: resume the pristine 50k head at a gentle LR
(5e-5) on pairs that present extracted curves 75 % of the time and predicted
curves 25 % of the time, both mapped to the same real audio target, with the
style crop taken from a different segment than the target so the style path
cannot leak pitch. On real LibriTTS-R audio with curves from the public
StyleTTS2-LibriTTS predictor, the ear-picked peak was **+2,500 steps**
(52.5k); quality degraded steadily after it. Short and gentle wins. (The
script that dumped those LibriTTS-R mixed pairs is not in this repo — it
needs a second, unmodified StyleTTS2 stack and its espeak tokenizer side by
side. The per-voice route below starts from the 50k checkpoint instead.)

**3. Per-voice marriage** (`dump_marriage_pairs.py` → `train_head_marriage.py`,
or `marry.sh`). For a cloned voice, dump pairs from the clone's *own* stack
(its text encoder, aligner, pitch extractor and predictor) and continue
~15k mixed steps at batch 16 (~4.3 h on an L40S). A coherence gate runs
first: if the clone's predicted register sits more than 30 Hz from the real
one, stop before spending anything (correlation is reported but waived: on
flat, calm voices Pearson correlation is uninformative).

## Results

- **Sealed forensic blind test** (7 files, listener hunting at full volume) †:
  the listener flagged exactly the three stock-decoder renders — including
  one with a pitch-based voiced/unvoiced gate, so the cheap fix does not
  work on the stock decoder — and **both head renders passed as the source
  voice itself.** A long-form sealed follow-up (our renders mixed with the
  source) gave all six files full marks †.
- **Speed:** ~197× real time on one L40S (a 5-minute passage in ~1.5 s) †.
- Our autocorrelation buzz metric scored the head *worse* than the stock
  decoder while the ear ranked it best. We retired the metric. Metrics and
  ears disagreed often enough on this model class that only blind listening
  decides.

## What failed, and the limits

| attempt | result |
|---|---|
| universal head on live predicted features, no marriage | rejected by ear (exposure bias) |
| marriage on extracted curves only, or only ~2.5k steps | disfluent on new voices: the bias re-baked |
| one voice's married head used for other voices | they all sounded like the same voice |
| a mel-predicting head + pretrained Vocos (4k → 150k steps) | robotic, then aged-sounding: regression on mel converges to a blurry mean at any budget |
| head with the melody renderer's per-sentence sampled styles | rejected by ear in our single test. That test fed the TTS model's acoustic style into the head instead of the head's own style fingerprint — a likely wiring error we have not re-tested |
| a bright, highly harmonic voice | marriage reduced its buzz but did not remove it |

The head is a smoother: on the same correct features its output correlated
0.42 with the real mel against 0.79 for the stock decoder †. It wins on
artifacts, not on detail. Two later findings changed how much you need it:

- with per-sentence sampled styles (`docs/MELODY.md`), quiet-frame tonal
  energy on one voice halved compared with an averaged style † — part of what
  the head cleaned up was caused by averaging;
- on the StyleTTS2 family, a noisy *source* (SNR < 46 dB) teaches the model
  its noise floor, which it then synthesises in the silences whatever decoder
  renders it (`docs/FINDINGS.md` §7). Gate the data first.

## Use it

```bash
pip install --no-deps "git+https://github.com/gemelo-ai/vocos@c859e3b7b534f3776a357983029d34170ddd6fc3"
# universal head from scratch (or download the released checkpoint, WEIGHTS.md)
python vocoder_head/prep_libritts.py --root /data/LibriTTS_R/dev-clean --out /data/lt_list.txt
python vocoder_head/dump_features.py --kikiri $KOMODO_WORK/kikiri --config /data/myvoice/config.yml \
  --filelist /data/lt_list.txt --wav-root /data/LibriTTS_R/dev-clean --out /data/pairs_lt --device cuda
python vocoder_head/train_head_gan.py --kikiri $KOMODO_WORK/kikiri --pairs /data/pairs_lt \
  --out /data/kvhead_universal --steps 50000
# marry it to a clone and render a probe
bash vocoder_head/marry.sh <stage2.pth> <first_stage.pth> <train_list.txt> <wavs/> \
  /data/kvhead_universal/ckpt_50000.pt /data/marriage 65000
```

(`dump_features.py` only needs the config for the auxiliary model paths and
`pretrained_model` = a converted `kokoro_base.pth`.) Never run the decoder
path in fp16 without a blind check: the original sine source's phase
accumulation scrambles in half precision.
