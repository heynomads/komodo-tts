---
language: de
license: apache-2.0
library_name: kokoro
base_model: hexgrad/Kokoro-82M
tags: [text-to-speech, kokoro, styletts2, german]
datasets: [HUI-Audio-Corpus-German]
---

# Komodo German base, stage 1 (DRAFT — not yet released)

A German multi-speaker warm start for Kokoro-82M, from the Komodo project's
Kokoro track. Use it as the starting point for a single-speaker German voice;
it is not a finished voice by itself. This release is **stage 1** only;
a stage 2 with style diffusion will be retrained with the full recipe and
released separately.

## Training

| | |
|---|---|
| warm start | Kokoro-82M (`kokoro-v1_0.pth`, converted) |
| data | HUI-Audio-Corpus-German, 11,286 clips, 29.6 h, 13 speakers (3 main speakers capped at 90 min; 10 further speakers with ≥ 45 min, capped at 150 min; 2 excluded by ear) |
| front end | espeak German via misaki `EspeakG2P`; `ʏ` → `y` |
| stage 1 | 10 epochs, batch 8 — final validation loss 0.306 |
| code | kikiri-tts under its former name `kokoro-deutsch`, mid-July 2026 — **TODO: exact commit** |
| config | `german/config_german_base.yml` in the Komodo repo |

## Evaluation

- Stage-1 probes: 7 of 7 rendered as speech; a German-speaking listener
  judged them about 90 % correct German.

## How to use

Warm-start **stage 1** of your clone from this checkpoint (identity is shaped
in stage 1 on this track — never run stage 2 only), then stage 2 with
`configs/komodo_melody.yml` (style diffusion and joint training on). Render
with `german/render_german.py`; write real umlauts; render at speed 1.0 if
your data was slowed.

## Limitations

- 13 speakers of audiobook narration: expect an audiobook register.
- Two speakers were excluded by ear for accent/delivery; the base reflects
  those choices.
- Stage 1 only: no trained style-diffusion module yet.
- Requires the symbol-vocabulary config of the code version it was trained
  with (shipped alongside; **TODO**).
- Synthetic speech made with this model should be disclosed as synthetic.

## Licence and attribution

Weights: Apache-2.0. Base model: Kokoro-82M by hexgrad (Apache-2.0).
Training data: HUI-Audio-Corpus-German by Puchtler, Wirth and Peinl,
released as CC0 by its authors. Training code: kikiri-tts by semidark
(Apache-2.0), StyleTTS2 by yl4579 (MIT).
