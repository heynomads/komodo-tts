# The Komodo German base (Kokoro track)

A multi-speaker German warm start for Kokoro-82M: train a German voice from
here instead of from the English base. This is part of the Kokoro track; the
default English engine (official StyleTTS2-LibriTTS) has no German base.
(† = measured on internal voices; see the README.)

| | |
|---|---|
| starting point | Kokoro-82M (English), converted with `training/convert_kokoro_base.py` |
| data | HUI-Audio-Corpus-German: **11,286 clips, 29.6 h, 13 speakers** |
| stage 1 | 10 epochs, batch 8, final validation loss **0.306** — **the release** |
| stage 2 | not released: to be retrained with the full recipe (diffusion on) on the pinned kikiri-tts code (see the end of this page) |
| front end | espeak German (via misaki's `EspeakG2P`), `ʏ` mapped to `y` |
| weights | planned for Hugging Face — see `WEIGHTS.md` |

## Data

HUI-Audio-Corpus-German is a studio-quality audiobook corpus of native
German speakers, released by its authors as **CC0** (check the licence at the
source before you redistribute anything derived from it). We built a balanced
13-speaker subset:

- 3 of HUI's main speakers, capped at **90 min** each;
- every speaker of HUI's "others" set with at least **45 min** of material,
  capped at **150 min** each;
- minus 2 speakers excluded by ear (a regional accent and an archaic
  delivery we did not want in a base);
- clips of 2–30 s with at least 3 words, resampled to 24 kHz mono 16-bit.

The cap is a **quality** choice: one dominant speaker collapses a base's
prosody toward that speaker.

For comparison: upstream kikiri-tts publishes its own German stage-1 base
trained on 51 HUI speakers (~51 h). Ours differs in the per-speaker cap and
the ear-vetted roster. We have not compared the two directly.

## Build it

```bash
# 1. data (download the HUI zips yourself from the official source)
python german/prep_hui.py --out /data/hui_de \
  --main SPEAKER_1=/dl/main1.zip --main SPEAKER_2=/dl/main2.zip --main SPEAKER_3=/dl/main3.zip \
  --others-zip /dl/others_clean.zip --exclude NAME_A --exclude NAME_B
python training/convert_kokoro_base.py --out /data/de_base/kokoro_base.pth
python german/build_lists.py --hui /data/hui_de --train-dir /data/de_base \
  --kokoro-base /data/de_base/kokoro_base.pth --balanced-subset 6100

# 2. stage 1 on everything (GPU-bound: ~27 min/epoch on an L40S)
export KOMODO_TRAIN_DIR=/data/de_base KOMODO_BASE_CONFIG=german/config_german_base.yml
python configs/make_config.py --out /data/de_base/config_s1.yml
cd $KOMODO_WORK/kikiri/StyleTTS2 && python train_first.py --config_path /data/de_base/config_s1.yml

# 3. stage 2 on the balanced subset (latency-bound: a 48 GB card at batch 8),
#    style diffusion and joint training ON (the config asserts it)
TRAIN_LIST=/data/de_base/train_list_balanced.txt python configs/make_config.py --out /data/de_base/config_s2.yml
python train_second.py --config_path /data/de_base/config_s2.yml
```

Render a check with `german/render_german.py` after the **first** stage-2
checkpoint, before anything else.

## What happened (including what failed)

**Stage 1 worked first time.** Validation loss 0.306; rendered probes were
7 of 7 speech, and a German-speaking listener judged them about 90 % correct
German before any stage-2 training.

**Stage 2, first attempt: a drone.** To save time on a slow GPU we ran it
with `diff_epoch: 999`, the joint stage off and `lambda_diff = lambda_sty = 0`
(kikiri-tts's default config also keeps diffusion off). Training losses
looked excellent — mel reconstruction 0.15, duration and F0 losses falling —
because teacher-forced training leans on the real audio. Fresh synthesis was
degenerate: 44 seconds of output for a 4-second sentence, through three
renderers. The same mistake also surfaces as an `UnboundLocalError: ref`
crash in `train_second.py` once joint training starts with diffusion off.
Three days were lost before we rendered a sample; since then a render after
the first stage-2 checkpoint is mandatory. **Those stage-2 checkpoints are
broken and are not released.**

**Stage 2, "take 4": alive, but from another code lineage.** With the style
losses on, `Diff` ≈ 0.91 and `Sty` ≈ 0.14 trained from the first steps; the
two style encoders finished distinct (output norms 1.49 / 1.78, against
identical 0.32 / 0.32 in the broken run); the prosody encoder stayed healthy
(output norm 3.75 on noise / 2.18 on real speech, where a flat-recipe clone
measured 0.37); every per-epoch render was speech, and a little more natural
than stage 1 by ear. Take 4 was trained with the recipe repository under its
former name (`kokoro-deutsch`), whose diffusion-transformer layout differs
from kikiri-tts `a12d0410`: a kikiri stage-2 warm start from it matched only
68 of 96 diffusion tensors and the strict loader refused. So take 4 is
evidence that the recipe works, not a releasable checkpoint. **Stage 2 will
be retrained with the full recipe** on the pinned kikiri-tts code.

**A German single-speaker clone on top of the base** (stage 1 warm-started
from the base, then stage 2), measured with `gates/flow_metrics.py` against
the speaker's real recordings †:

| | duration jitter | word-duration correlation |
|---|---|---|
| real speech of the speaker | 0.45 | — |
| clone, flat recipe | 0.11 | 0.70 |
| clone, rebuilt with style losses on | **0.25** | **0.82** |
| our acceptance bar | 0.30 | 0.90 |

The rebuild delivered the whole gain; more epochs, an SLM polish and a
continuation all landed at or below it. The remaining gap traced to that
clone's **corpus**, not the base: generic narration at normal pace, slowed
by 15 %, with an audible defect rate of roughly 15–30 % † — real slow speech
articulates differently (longer vowels, softer consonants). German vowel
length is phonemic (*Staat* / *Stadt*), so flattened long/short contrast is
heard as mispronunciation too. Corpus domain and pace must match what the
voice will say.

**On this track, warm starts must run stage 1.** A German clone trained with
stage 2 only on top of the base came out as a different, faster-speaking
person (median pitch 243 Hz against the speaker's 209 Hz †): on the Kokoro
track, voice identity is shaped in stage 1. (On the default track stage 1 is
skipped by design; see `docs/FINDINGS.md` §14.)

## Rendering German

There is no German module in misaki, so the renderer phonemizes with espeak
and calls `KModel` directly:

```bash
python german/render_german.py ckpt.pth voicepack.pt out.wav --text-file text_de.txt --speed 1.0
```

- Write real umlauts. espeak reads "duerfen" as gibberish, and a blind
  ue → ü replacement breaks "Steuer" and "aktuell".
- When a word sounds wrong, print its phonemes before blaming the model.
- Render at `--speed 1.0` if the training audio was already slowed; slowing
  twice degraded the voice.
- Voicepacks: extract with the two-checkpoint form (`--style-encoder-model`
  = the stage-1 checkpoint).

## Before the weights go public

- Stage 1: pin the exact `kokoro-deutsch` / kikiri-tts commit it was trained
  with (we did not record it), ship that version's symbol-vocabulary config
  with the checkpoint, and verify a German render end to end.
- Stage 2: retrain on the pinned kikiri-tts code with
  `german/config_german_base.yml` (diffusion from epoch 2, joint training on,
  `lambda_diff = lambda_sty = 1.0`), render after the first checkpoint, and
  release it as a separate checkpoint. Tracked in `WEIGHTS.md`.

## Throughput notes

- Stage 1 is GPU-bound (~99 % utilisation, ~27 min/epoch on an L40S).
- Stage 2 is latency-bound in every fork we tried (13–18 s/step at ~2 % GPU:
  a per-clip style-encoder loop and per-op NaN-guard host syncs). A cheaper
  48 GB card did the same stage-2 work at 44 % of the price.
- Batch 12 and 16 ran out of memory at 44.4 GB (~2.7 GB per item from the
  decoder's waveform-length convolutions): batch 8 is the ceiling on 48 GB.
- `patches/vectorize_duration_mask.py` removes one of those per-step syncs.
