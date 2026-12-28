# Training your own Komodo voice

**One voice, one rented GPU, 1-3 hours of clean recordings.** This page is the recipe, what we measured on the way,
and what did not work. To only *use* Komodo you need none of it: see the [README](../README.md).

A finished checkpoint becomes a voice for the `komodo` command with one step:

```bash
VOICEPACK=myvoice.voicepack.pt CKPT=... CFG=... python render/komodo_session.py     # writes the reference styles
python tools/export_voice.py --ckpt epoch_2nd_00019.pth --config config.yml --voicepack myvoice.voicepack.pt \
    --name myvoice --out voices/myvoice
komodo say "Hello." -v voices/myvoice
```

Rules: only voices you have the right to clone, and say that the speech is synthetic.

## The recipe (default engine)

| | |
|---|---|
| base | `yl4579/StyleTTS2-LibriTTS`, `Models/LibriTTS/epochs_2nd_00020.pth` (revision `3aa7ba7f`); no Kokoro weights |
| code | `yl4579/StyleTTS2` at `5cedc71c`, torch 2.0.1 + cu118 |
| stages | stage 2 only: `second_stage_load_pretrained: true` loads the official checkpoint directly (stage 1 is skipped) |
| schedule | `epochs_2nd` 20, batch 2, `max_len` 260, style diffusion from epoch 2, joint training (decoder, critic) from epoch 4 |
| SLM critic | `min_len` 120, `max_len` 160, `batch_percentage` 1.0, `scale` 0.03, instrumented so the run fails if it never fires |
| melody dial | `lambda_F0` 2.5 |
| front end | espeak `en-us`, punctuation and stress kept, end to end |
| data | one speaker, 1–3 h, clips 2.5–11.5 s, source SNR ≥ 46 dB, no music |
| render | `render/komodo_session.py`: sacrificial sentence zero, md5-seeded style draw per sentence, ½ word-matched clip + ½ anchor as full 256-dim vectors, `alpha` 0.3 / `beta` 0.7, 10 diffusion steps, pitch-centre lock |

One command on a GPU box runs all of it, with every gate:
`bash training/train_official.sh` ([`docs/CLONE_A_VOICE.md`](CLONE_A_VOICE.md)).

## What we found

The short version; the evidence is in [`docs/FINDINGS.md`](FINDINGS.md).

- **Start from clean weights.** Stock Kokoro-82M voices carry a faint buzz
  in quiet passages; the official StyleTTS2-LibriTTS checkpoint (the same
  architecture and decoder, trained on human speech only) does not. Our
  best English voices were all fine-tunes of it.
- **The naturalness critic switches itself off.** StyleTTS2's SLM critic
  silently skips every step in three common configurations. Instrument it
  and gate the run on its fire count.
- **The buzz in a fine-tune is a data problem.** Source SNR separated buzzing
  from clean clones with no overlap; the model learns its diet's noise floor
  and synthesises it, most audibly in silences. Gate sources at 46 dB.
  (An earlier decoder explanation was tested and retracted.)
- **Melody is a training knob and a rendering discipline.** `lambda_F0` 2.5
  was the first training change that moved melody; at render time, sample a
  style per sentence, anchor it to a real clip, and lock the pitch *centre*
  between sentences while leaving the contour inside them alone.
- **More data is not the lever** past 1–3 h; recording gear is not the rule,
  measured noise is.
- **What is still unsolved:** a residual mechanical quality on some voices,
  which is three different defects; about 30 attacks did not remove the
  per-voice part, and 13 attempts to predict which voices get it failed.
- **Process:** gate on effects, not existence; measure obedience before an
  ear test; a failed control makes a result void, not null; measure twice
  with independent methods; never compare verdicts across listening packs.

## Two tracks

| | **StyleTTS2-official (default)** | **Kokoro track** |
|---|---|---|
| base weights | official StyleTTS2-LibriTTS | Kokoro-82M (hexgrad, Apache-2.0), converted |
| use it for | the best English voice quality we reached | a small 82M engine; German; the vocoder head |
| training | `training/train_official.sh` (stage 2 only) | `training/setup_box.sh` → `pilot.sh` → `train.sh` (stages 1 + 2, kikiri-tts) |
| config | `configs/styletts2_libritts/` | `configs/komodo_melody.yml` (style diffusion turned back on) |
| front end | espeak | misaki (178-symbol Kokoro table) |
| render | `render/komodo_session.py` | `render/komodo_render.py`, `render/render_voicepack.py` |
| extras | — | German base (`docs/GERMAN.md`); KokoroVocosHead, a decoder without a sine oscillator (`docs/VOCODER_HEAD.md`) |

## Results

Every number says what it was measured on. **†** = measured on internal
voices whose audio we cannot share. **The Hi-Fi TTS 6097 demo voice is trained**
with this recipe, stopped at epoch 16 of 20 by its 5.6 h budget: 150 min of public CC-BY audio, one
A100 (about $12 in total), 100 % word accuracy on the six narration texts,
renders at about 23x real time. Scripts and numbers: [`demo/`](../demo/README.md).
Its numbers will replace the † rows as we measure them.

| what | result | measured on |
|---|---|---|
| clean base | stock Kokoro-82M voices buzz faintly; official StyleTTS2-LibriTTS zero-shot renders do not | public checkpoints, by ear |
| critic dose | `scale` 0.03 beat 0.01 blind; 0.05 and 0.075 sounded worse | † default track |
| melody dial | `lambda_F0` 2.5 won a blind triple; pitch travel 99.5 vs a source range of 96–106 (81.4 at the 1.0 default) | † default track |
| what makes a clone buzz | source SNR, 10 fine-tunes, no overlap: buzzing 29–44 dB, clean 48–70 dB → a 46 dB gate | † default track |
| pitch-centre lock | sentence-centre drift 9.42 → 0.07 Hz while within-sentence range rose 129 → 134 Hz | † Kokoro track |
| per-sentence style sampling | spread of sentence melodies 1.79 → 7.68 Hz; listener told three 52 s files apart and preferred both melody renders over the source voice | † Kokoro track |
| style engine alive after melody training | prosodic style norm 0.35 → 2.07 | † Kokoro track |
| data | 21 min: every clone identified blind · 90 min (1,694 clips): 1 of 3 clones rated as human as the real files | public: one LibriTTS-R speaker; Hi-Fi TTS reader 6097 (Kokoro track, June recipe) |
| data, default track | clean clones from ~1.3 h and ~3.5 h; a 6.5 h corpus still carried the mechanical layer | † default track |
| held words | LibriTTS has holds ≥ 500 ms on 0.03 % of phonemes (≥ 100 ms: 2.35 %) | public: LibriTTS dev-clean |
| text encoder during fine-tuning | never stepped (absent from the optimizer step list): weights move by exactly 0 | code + † checkpoints |
| German base, stage 1 | validation loss 0.306; 7/7 probes rendered as speech | public: HUI-Audio-Corpus-German |
| vocoder head | sealed 7-file blind test: the listener flagged exactly the three stock-decoder renders; both head renders passed as the source voice | † Kokoro track |
| speed | default renderer 28.3× real time sequential on one A100, 107× with sentences batched (batch 16); Kokoro + head ~197× on one L40S | † checkpoints; speed does not depend on the voice |

**What did not work** — read before you spend money:

- Melody training does not fix texture, and render-time curve edits are
  mostly ignored by the decoder (measure obedience first).
- More data, a foundation retrain on a 15.6 h multi-speaker corpus, critic
  dose and about 30 targeted attacks did not remove the per-voice mechanical
  layer; fine-tuning *suppresses* the base model's own layer, but some voices
  come out with their own.
- Recombining the two halves of style vectors, best-of-N sampling, a noise
  bed under the voice and post-render denoising all failed by ear.
- The vocoder head and the melody renderer have not been combined
  successfully (one probably mis-wired attempt).
- The pipeline is 24 kHz end to end: nothing above 12 kHz. Bandwidth
  extension or a native 44.1/48 kHz retrain are the open fixes.

## Quick start (default track)

```bash
git clone <this repo> komodo-tts && cd komodo-tts
python gates/snr_gate.py /data/recordings           # >= 46 dB on the original audio, or expect a buzz

# one GPU box (A100-40GB): env, pinned upstream + base weights, corpus, prep,
# champion config, critic gate, probes every epoch, final renders, burst report
export KOMODO_WORK=/root VOICE=myvoice
bash training/train_official.sh --raw /data/recordings     # or --hifitts <root> 6097, --jsonl <corpus>, --prepared

# render any script with the champion renderer (narration pacing shown)
CKPT=/root/tr/logs/epoch_2nd_00019.pth CFG=/root/tr/config.yml \
METADATA=/root/work/metadata_refs.json CLIPS_DIR=/root/work/originals REF_PREFIX=myvoice_ \
ST2DIR=/root/st2 SESSION_TXT=script.txt OUT=out/ GAP_SENT_S=0.45 GAP_OPEN_S=0.3 GAP_CUE_S=1.2 \
/root/venv_official/bin/python render/komodo_session.py
```

Expect about 5-6 h and about $12 per voice on one rented A100. On Modal:
[`jobs/modal_train.py`](../jobs/modal_train.py). espeak-ng must come from your
package manager (GPLv3; not bundled).

## Repo map

```
README.md  LICENSE  NOTICE  WEIGHTS.md
docs/
  CLONE_A_VOICE.md   the tutorial: data rules, every gate, the default track; Kokoro track in Appendix A
  MELODY.md          why voices go flat, the training side, the champion renderer exactly
  FINDINGS.md        21 findings: silent failures, the buzz, the three defects, measurement laws
  GERMAN.md          the German base (Kokoro track): data, recipe, what failed
  VOCODER_HEAD.md    KokoroVocosHead (Kokoro track): design, training, marriage, limits
training/
  train_official.sh  default track, end to end (provider-neutral)
  official_corpus.py corpus builder: raw recordings | Hi-Fi TTS reader | cut corpus
  setup_box.sh convert_kokoro_base.py prep_corpus.py pilot.sh train.sh smoke_train.sh   (Kokoro track)
configs/
  styletts2_libritts/  default track: make_config.py (champion recipe), prep_espeak.py
  komodo_melody.yml make_config.py                       (Kokoro track)
render/
  komodo_session.py  default-track champion renderer
  komodo_render.py render_voicepack.py                   (Kokoro track)
  texts/             probe_en.txt (per-epoch probes), long_form_en.txt, calm_guided_en.txt
jobs/modal_train.py  the default-track recipe as a Modal example
patches/             exact-match edits to upstream: critic fire counter (both tracks),
                     strict checkpoint loader, vectorized duration mask (Kokoro track)
gates/               snr, numeric, burst, asr, voice, flow metrics, slip, ear ladder
tools/               cut_and_transcribe.py, corpus_trial.py, prune_corpus.py, blind_pack.py
vocoder_head/ german/  Kokoro-track extras
model_cards/         Hugging Face model cards (demo voice: final; the others: drafts)
```

## Credits

Komodo is built on StyleTTS 2 (yl4579, MIT).

- **StyleTTS 2** by Yinghao Aaron Li et al. (yl4579): architecture, training
  code (MIT) and the StyleTTS2-LibriTTS checkpoint that the default track
  fine-tunes.
- **Kokoro-82M** by hexgrad (Apache-2.0): the base of the Kokoro track only —
  the German base, the KokoroVocosHead's text features and the Kokoro-track
  voices.
- **kikiri-tts** (formerly kokoro-deutsch) by semidark (Apache-2.0): the
  Kokoro fine-tuning recipe and StyleTTS2 fork the Kokoro track trains with.
- **Vocos** by Gemelo AI (MIT): ConvNeXt and ISTFT blocks of the vocoder head.
- **Data:** Hi-Fi TTS (NVIDIA, CC BY 4.0) for the demo voice; HUI-Audio-Corpus-German
  (CC0) for the German base; LibriTTS-R (CC BY 4.0) for the vocoder head.
- **Tools:** espeak-ng (GPLv3, not bundled), phonemizer, misaki, WavLM,
  faster-whisper / Whisper, PANNs, resemblyzer, DeepFilterNet, librosa.

Full attributions: [`NOTICE`](../NOTICE).

## License and use

Code and documentation: Apache-2.0 ([`LICENSE`](../LICENSE)). Weights carry
their own licence and data provenance ([`WEIGHTS.md`](../WEIGHTS.md)). The
StyleTTS2-LibriTTS base weights' terms: commercial use is fine when the
voice is that of an open-access speaker (such as a Hi-Fi TTS or LibriTTS
reader); otherwise you must state clearly that the speech is synthetic.
Clone only voices you have the right to clone, and disclose synthetic speech.
