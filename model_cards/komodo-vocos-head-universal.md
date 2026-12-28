---
license: apache-2.0
tags: [vocoder, kokoro, vocos, text-to-speech]
datasets: [LibriTTS-R]
---

# KokoroVocosHead — universal (DRAFT — not yet released)

A drop-in replacement for Kokoro-82M's decoder with **no F0 sine source**:
a Vocos-class network (Conv1d embed → 8 ConvNeXt blocks with per-layer FiLM
style conditioning → ISTFT head, n_fft 1200, hop 300) that consumes the same
inputs as Kokoro's decoder — aligned text features, F0, energy, and a
128-dim style — and outputs 24 kHz audio. ~16 M parameters. From the Komodo
project.

## Why

Stock Kokoro-82M voices carry a faint buzz in quiet passages and sentence
ends. The official StyleTTS2-LibriTTS weights, with the same architecture and
decoder, do not, so it lives in the Kokoro weights lineage; post-processing
could not remove it and fine-tuning the decoder did not. This head replaces
Kokoro's iSTFTNet decoder (which drives a sine oscillator from the predicted
pitch) with one that has no oscillator at all.

## Training

| | |
|---|---|
| data | LibriTTS-R dev-clean, 4,629 clips (1.8–16 s) |
| features | extracted through the exact ground-truth path of the StyleTTS2 training code (aligner → text features; JDC → F0; log-norm → energy) with the Kokoro-82M text encoder, 16 kHz-default mel basis |
| losses | mel ×45, multi-period + multi-resolution discriminators, feature matching ×2 (Vocos recipe); conditioning curves randomly smoothed; fp32 |
| style | style encoder (StyleTTS2 architecture) trained jointly from the mel — included |
| steps | 50,000 at batch 24 (one L40S, ~1.34 it/s) |
| forward | `forward_version: "legacy"` (F0 / 400, raw energy) |

## Use

Not for direct use on a cloned voice's predicted curves: a head trained only
on extracted curves fails on predicted ones (exposure bias). Fine-tune it on
your voice with dialect exposure (`vocoder_head/marry.sh` in the Komodo repo,
~15k steps, 25 % predicted curves), then render with
`vocoder_head/render_with_head.py`. Compute the style with **this
checkpoint's own style encoder**, never with the TTS model's.

## Evaluation

- First listen (80 s montage): the buzz was gone and the result was very
  close to real recordings, though slightly monotone.
- After per-voice marriage, in a sealed 7-file forensic blind test the
  listener flagged exactly the three stock-decoder renders; both head
  renders passed as the source voice †.
- ~197× real time on one L40S inside the full Kokoro pipeline †.

(† = measured with an internal voice; to be re-measured on a public voice
before release.)

## Limitations

- Smoother than the stock decoder (mel correlation 0.42 vs 0.79 † on the same
  correct features): it trades detail for the absence of tonal artifacts.
- Not validated with per-sentence sampled styles (one failed attempt,
  probably mis-wired).
- On a bright, highly harmonic voice the married head reduced but did not
  remove the buzz.

## Licence and attribution

Weights: Apache-2.0. Training data: LibriTTS-R by Koizumi et al., CC BY 4.0
(derived from LibriTTS / LibriSpeech). Building blocks: Vocos by Gemelo AI
(MIT). Text encoder features: Kokoro-82M by hexgrad (Apache-2.0).
