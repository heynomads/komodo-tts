# Findings: what it took to make this work

Lessons from several months of training, rendering and blind listening on
StyleTTS2-family models. Each entry says what happened, the evidence, and
the rule we now follow. Tags say where it was measured:

- **[official]** fine-tunes of the official StyleTTS2-LibriTTS checkpoint (Komodo's default track)
- **[Kokoro]** fine-tunes of Kokoro-82M (the Kokoro track)
- **[code]** a property of the upstream training code: check it by reading the code
- **[public]** a number measured on public data
- **†** a number measured on our internal voices, whose audio we cannot share

Most of these failures were **silent**: no error, plausible losses, wrong
model. The common fix: make the mechanism observable and gate on its
*effect*, not on its existence.

Contents: 1 critic · 2 phantom load · 3 weight-norm names · 4 mel basis ·
5 Vocos.decode · 6 hard-cut prep · 7 the buzz · 8 diffusion and joint stages ·
9 data · 10 the melody dial · 11 pitch–loudness coupling and obedience ·
12 throughput · 13 the three defects · 14 what trains when on the default
track · 15 the upstream fine-tune defaults trap · 16 seeds · 17 the 24 kHz
ceiling · 18 listening hygiene · 19 measurement laws · 20 the engine survey ·
21 shorter lessons

---

## 1. The SLM critic disables itself silently, three ways [code]

StyleTTS2's SLM adversarial loss (`Modules/slmadv.py`, a WavLM judge) is the
only loss that trains the *predicted* prosody path against a perceptual
critic. When its filters reject every sample it returns `None` and the step
is skipped, with no warning. Three triggers:

1. **`min_len` > data `max_len`.** The default `slmadv_params.min_len: 400`
   with a fine-tune `max_len: 260` means no clip can ever pass.
2. **Batch too small for `batch_percentage`.** `batch_size 2 ×
   batch_percentage 0.5` collects at most one clip, and
   `if len(sp) <= 1: return None`.
3. **Uniformly long clips.** The critic computes
   `mel_len = clamp(min(output_lengths)/2 − 1, min_len//2, max_len//2)` and
   uses a clip only if its length is **greater** than `mel_len`. With the
   critic's `max_len` equal to the data `max_len` (260), `mel_len` caps at
   130, and a corpus of long clips truncated to 260 frames has length exactly
   130: `130 > 130` is false. Zero fires for 12 epochs †.

**Fix:** `min_len 120`, `batch_percentage 1.0`, critic `max_len` 120–160
(**below** the data `max_len`), and make it observable
(`patches/instrument_slm_critic.py` prints `SLMADV_FIRED n=…` every 25 fires).

**Gate on the count, and know the schedule.** One run logged 93 fires and
looked healthy; the first run that audibly improved fired 4,851 times †.
`training/train_official.sh` fails a run with zero fire lines and warns
under 1,000. Fires only begin at `joint_epoch`: a guard that demanded a fire
within 12 minutes killed a healthy run, and a fixed 3-hour guard would kill
one on a large corpus. Arm the guard when joint training begins.

**Dose** (`scale`): 0.03 beat 0.01 blind †; 0.05 and 0.075 sounded worse †.

## 2. The phantom checkpoint load: `module.` + `strict=False` [code, Kokoro]

The training code's `load_checkpoint` printed "`predictor loaded`" while
loading **zero** tensors: stage-2 checkpoints store keys under a
DataParallel `module.` prefix, the loader looked them up bare, and
`load_state_dict(strict=False)` swallowed the mismatch. Every resume we ran
(three learning rates) trained a blank model and rendered a drone.

Fingerprints: warm-start losses open at beginner levels (duration ~17–19, F0
~16.5 instead of ~1 and ~7 †); a module-by-module weight diff shows every
trainable module moved by ~1.2 while frozen ones sit at ~0. **Diff
checkpoints module by module before theorising.**

**Fix** (`patches/strict_checkpoint_loader.py`): strip the prefix, print
`n/m tensors matched` per module, refuse below 90 %. The default track's
renderer (`render/komodo_session.py`) asserts the same 90 % per module.

A second disguise: older checkpoints carry spectral norm as
`weight_orig / weight_u / weight_v` while newer torch builds
`parametrizations.weight.original / .0._u / .0._v`. `weight_v` exists in both
old weight-norm and old spectral-norm naming, so a converter written for
weight norm silently loaded 16 of 67 tensors of a style encoder. Disambiguate
per module and assert ≥ 90 % on every load.

## 3. `weight_g / weight_v` ↔ `parametrizations` [code]

kikiri's StyleTTS2 fork saves weight norm with PyTorch's new parametrizations
API; the pip `kokoro` package builds modules with the old `weight_g`,
`weight_v` names, and `KModel`'s loader falls back to `strict=False` on
foreign checkpoints: 256 decoder tensors stayed random and the voice droned
[public: a LibriTTS-R speaker]. Loading the official checkpoint (old names) on
torch ≥ 2.1 without conversion gave a 438-of-678-tensor partial load.

**Fix:** convert names explicitly (`render/render_voicepack.py`,
`vocoder_head/compat.py`) and verify. torch 2.0.1 loads the old names
natively, which is why the default track pins it.

## 4. The mel transform that defaults to 16 kHz [code]

`meldataset.py` builds `MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200,
hop_length=300)` with **no `sample_rate`**, so torchaudio lays out a 16 kHz
filterbank over 24 kHz audio. Every frozen component was trained on that
basis. **Rule:** import `to_mel` / `preprocess` from the training code; never
build a mel transform by hand, and do not "fix" the missing argument.

## 5. `Vocos.decode` runs under `inference_mode` [code]

`Vocos.decode()` returns an inference tensor that cannot be saved for
backward. A run that trained "through" a frozen Vocos with an audio-domain
loss got **zero gradient** from it and was identical to the previous run.
**Fix:** call `vocos.head(vocos.backbone(mel))` inside a training graph.

## 6. The hard-cut prep buzz, and the 30 ms fade [Kokoro]

Our first prep concatenated trimmed speech straight onto zero padding. Every
clip ended in a hard step and the model learned it as part of the voice
(splice edge 0.0018 RMS against a 0.00003 source tail †). A ~30 ms cosine fade
took the edge to zero; `training/prep_corpus.py` fades both edges. At render
time the opposite rule applies: fades of 120 ms and more were heard as
cut-off letters.

## 7. The buzz: a data problem, and a silence artifact [official]

We trained 13 voices with one frozen recipe; four came out clean, the rest
had a buzz in their silences and sentence ends. Training was ruled out first
(the same voices at their judged epoch and at 2–2.4× the training were
matched as the same in a sealed blind test †). Then we measured the
**source recordings**: speech level minus noise floor (10th-percentile frame
energy), median over a few clips per voice.

| | source SNR † |
|---|---|
| six clones the listener heard buzzing | 29.1, 30.7, 32.2, 35.0, 40.7, 43.9 dB |
| four clean clones | 47.7, 48.0, 53.0, 69.5 dB |

No overlap, correctly ordered, and one buzzing voice whose recording the
listener had not flagged measured 30.7 dB: a prediction the ear had missed.

**Mechanism (corrected).** We first explained it in the decoder: silent
frames carry a tiny predicted pitch, `voiced_threshold = 0` marks them voiced,
and a sine plays. **That explanation is retracted.** The default parameter
reads 0, but the decoder is constructed through a misspelled keyword
(`voiced_threshod=10`, `Modules/hifigan.py` in the official repo; Kokoro's
`istftnet.py` does the same), so the live threshold is 10 Hz. On a buzzing
voice 100 % of quiet-frame predicted pitch sat below 10 Hz: those frames are
already unvoiced, and forcing them unvoiced changed the render by **0.00 %** †.
What stands is the measurement and the older description: **the model learns
its diet's noise floor and synthesises it**, through the mel/decoder path, and
it is heard where nothing masks it: in silences and at sentence ends.

**Rules:** `gates/snr_gate.py` ≥ 46 dB on the original recordings before
renting anything (it would have predicted 6 of our 13 bad runs for free).
Denoise the *training diet*, not the render: post-render denoising measured a
1 % change †. No render-time switch helps. We had eight failed acoustic
predictors before this one; this one measures background noise to predict a
complaint about background noise, so treat a pass as worth a GPU, never as a
promise. It says nothing about the mechanical layer (§13). The gate in this
repo re-implements our measurement; calibrate it on your own clips.

The Kokoro track has a second, separate buzz in the weights themselves
(`docs/VOCODER_HEAD.md`).

## 8. Diffusion and joint stages are load-bearing [Kokoro, public]

To save time we trained a German base with `diff_epoch: 999` and the joint
stage off. Losses looked excellent (mel 0.15) because teacher-forced training
leans on the real audio; fresh synthesis was a drone: 44 s of output for a
4 s sentence, through three renderers. The `UnboundLocalError: ref` crash at
the start of joint training is the same mistake's other face. Three days lost.

- `diff_epoch` and `joint_epoch` must be **below** `epochs_2nd`, and
  `lambda_diff` / `lambda_sty` non-zero (both config generators assert this).
- **Render after the first stage-2 checkpoint.** Mel loss is not evidence of
  a renderable voice. Both training paths render a probe from every epoch.
- **Pilot before commit** (`training/pilot.sh`, Kokoro track): a 10-minute
  miniature caught missing dependencies, dead losses and an incompatible warm
  start more than once.

## 9. Data: how much, and what kind [both]

**Current rule (default track): 1–3 h of clean, in-register speech from one
speaker is plenty.** Clean clones came from ~1.3 h † and ~3.5 h †; a 6.5 h
pristine corpus still cloned with the mechanical layer †. Size is a real but
small quality axis, not the lever for the layer.

**Recording gear is not the rule; source SNR is.** One speaker recorded on a
cheap home microphone cloned clean while another, recorded on a studio
condenser, did not †. Gear and "production quality" did
not predict the outcome; measured background noise did (≥ 46 dB, §7; the
condenser recording measured below it †). So: do not throw away a source for
sounding home-made, and do not trust one for its microphone; measure it.

**Superseded:** the Kokoro-era curve "90 min minimum, ~4.5 h plenty". Its
public points still hold for that track: 21 min of one LibriTTS-R speaker →
every clone identified blind; 90 min of one Hi-Fi TTS reader (1,694 clips) →
1 of 3 clones rated as human as the real files [public, Kokoro, June recipe].
The 4.5 h point (indistinguishable at normal volume) was internal and from a
synthetic source †.

Rules that survived every era: one speaker, no music anywhere, the register
you want (pace and colour are learned from the clips), audible natural
breaths, first-generation recordings. Synthetic training audio is risky:
five of five clones trained on TTS-generated corpora came out worse than their
sources in one batch †. Corpus prosody is the ceiling: a corpus spoken in one
fixed style teaches one style.

## 10. `LAMBDA_F0`: the melody dial [official]

The pitch and energy reconstruction losses are smooth-L1 (mean-seeking), and
the F0 term is in **raw Hertz** (not perceptually uniform). Raising
`lambda_F0` pushes the predictor away from "predict the average melody".
Two arms, one variable, blind triple: **2.5 won** †, and the melody metric
agreed (pitch travel 99.5 against a source range of 96–106; 82.7 for 0.3;
81.4 for the 1.0 baseline †). The first training knob that moved melody at
all. It is a melody dial, not a texture fix.

Related: retraining only the prosody predictor with a semitone loss cut its
held-out pitch error 62 % (2.51 → 0.95 st) †, but most of that was simply
more training, and by ear it was mixed. A score is not a proxy for the ear.

## 11. Pitch–loudness coupling, and measuring obedience [official]

Pitch (F0) and loudness (N) share one LSTM in the predictor. We suspected
over-coupling behind the mechanical sound and decoupled them at render time:
it helped one sentence of three †. **Not the cause.** Predicted loudness dips
were 1.79× deeper than real ones †, but capping them changed nothing audible,
because the decoder **obeyed only 6–26 %** of the requested lift † and
re-created the fade from the rest of its conditioning. `N` is loudness, not
breath, and the decoder treats it as a coarse hint.

**Law:** before ear-testing any render-time curve edit, measure the rendered
acoustic change at the edited frames. A knob the decoder ignores cannot be
heard, and a pack built on it wastes a listening session. Render-time edits
are attenuated; curve dynamics are fixed on the training side.

## 12. Throughput [both]

| path | speed |
|---|---|
| default-track session renderer, sequential (`render/komodo_session.py`), one A100 | 28.3× real time † |
| same model, sentences batched (a serving renderer, not in this repo), one A100 | 99.7× at batch 8 → **107.4× at batch 16** → 101.2× at batch 32 † |
| Kokoro backbone + vocoder head, one L40S | ~197× real time † |
| Kokoro melody renderer vs flat, laptop CPU | 11.9× vs 17.4× (1.46× the compute) † |

† measured with internal checkpoints; speed does not depend on the voice.
Batch sentences, not frames. Never run the NSF decoder in fp16 without a blind
check: its sine source accumulates phase with a cumulative sum that scrambles
in half precision.

## 13. The three defects, and the ceiling we did not break [official]

After the buzz was solved, a residual mechanical quality remained on some
voices. It is three different things; do not conflate them:

| | what it is | status |
|---|---|---|
| **A** | the predicted pitch/loudness curves sound machine-made; dose varies by voice | Localised: real curves through the same decoder sounded clean, 5 of 5, blinded †. A learned pitch-curve discriminator inside stage 2 (λ 0.05) gave the first blind reduction, only on voices that were already nearly clean †. |
| **B** | a per-voice scar from fine-tuning: survives real curves, untouched by curve repair | Unpredictable: about 30 targeted attacks and **13 attempts to find a rule** for which voices get it all failed †. Route around it: train candidates and keep the ones that come out clean. |
| **C** | stretched words and breaths: the decoder's text input is constant for every frame of a phoneme, so long holds render as frozen frames | Architecture [code]. The longest hold our engine produced was 150–175 ms † (longer measured words were gap bleed). Survived real curves and more data. |

**Held-word census [public].** On LibriTTS dev-clean (6,086 phonemes, the
model's own aligner) holds of ≥ 100 / 200 / 300 / 500 ms are 2.35 / 0.92 /
0.43 / 0.03 % of phonemes. At very stretched lengths the base model's data is
nearly empty; a slow guided-speech corpus of ours had 3–52× more †. If your
voice stretches words, expect C.

**What a foundation retrain taught us** (a multi-speaker base built from the
official checkpoint plus a 15.6 h multi-speaker corpus we are not able to
share †): more in-domain data did not help (the new base was level with or
behind the existing fine-tunes in three blind tests †); the raw bases, ours
and the official one, both sounded slightly mechanical while the fine-tune
sounded better, so **fine-tuning suppresses the base's layer**; and the
speaker's own recordings had no layer while the renders did, so **the layer
is added by the model**, not carried in by the data. A contaminated base
stays contaminated after specialisation.

We ran about 30 attacks: decoder surgery, curve correction, excitation
changes, data volume up and down, pitch shifts, critic doses, a predictor-only
adapter (worse than zero-shot †), held-vowel jitter, duration caps. We report
this so you do not spend the same months.

## 14. What trains when on the default track [code]

- `second_stage_load_pretrained: true` with `pretrained_model` = the official
  checkpoint makes `train_second.py` load that checkpoint directly; it never
  reads `<log_dir>/first_stage.pth` (the `load_pretrained` branch, ~line 140).
  **Stage 1 is skipped on this track.** Our pipeline copies the checkpoint to
  `first_stage.pth` anyway; `epochs_1st` is unused.
- The decoder and the acoustic style encoder only step from `joint_epoch`
  (`optimizer.step('decoder')`, `train_second.py:469` at the pinned commit);
  diffusion from `diff_epoch`.
- **The text encoder is never stepped**: it is absent from the optimizer's
  step list, so its weights move by exactly 0 †. Across our fine-tunes the
  decoder and style encoder moved 1–2 %, the prosody/text-context path
  10–30 % †.
- Contrast the Kokoro track, which warm-starts from converted Kokoro weights
  and **must run stage 1**: a stage-2-only German clone came out as a different,
  faster-speaking person (243 Hz against a 209 Hz speaker †).

## 15. The upstream fine-tune defaults trap [code]

Upstream's `Configs/config_ft.yml` (for `train_finetune.py`) schedules 50
epochs with style diffusion from epoch 10 and joint training (decoder, SLM
critic) from epoch 30, and keeps `slmadv_params.min_len: 400`. Shorten the
run without moving those numbers and diffusion and the critic never train,
with no warning. Our recipe uses `train_second.py` with the LibriTTS config
and sets `diff_epoch 2`, `joint_epoch 4`, `epochs_2nd 20` explicitly.

## 16. Seeds: reproducibility, and an identity dial [official]

The session renderer seeds each sentence's style draw with `md5(sentence)`.
Renders are reproducible and A/B-comparable, but **every file a listener
judges uses the identical draw** for a given sentence. A salt on the seed
(`SEED_SALT`, our patch, not in the certified renderer) proved bit-neutral when
empty (146/146 lines identical) and changed every line when set †; six salted
takes all kept the mechanical layer †: the draw modulates it, never removes it.

**The seed is an identity dial.** With `beta 0.7`, 70 % of each sentence's
prosodic style comes from the random draw. On a model trained on two speakers
the draw was bimodal and sentences flipped between the parents; one constant
seed for every sentence roughly halved sentence-centre drift (4.78 → 2.73 Hz †),
and a different constant seed gave a different, still consistent voice from the
same checkpoint (144 → 136 Hz †). For one-speaker voices the per-sentence md5
seed is the certified behaviour.

## 17. The 24 kHz air ceiling [both]

The whole pipeline is 24 kHz: nothing above 12 kHz exists in any voice it
makes, and next to 44.1 kHz originals the missing top octave was audible on
wired headphones. Upsampling for delivery does not add it back. Fix paths: a
bandwidth-extension post-step (AP-BWE is a fast, published candidate) or a
native 44.1/48 kHz decoder retrain. We have tested neither in a blind pass.

## 18. Listening hygiene [process]

- **Blind and sealed.** Shuffle, neutral names, the key closed until the
  verdict (`tools/blind_pack.py`). Sighted verdicts reversed under blinding.
- **md5 every file.** Two byte-identical files once drew opposite verdicts in
  different packs. **Never compare verdicts across packs**; every pack carries
  its own real anchor and a byte-identical duplicate as a same-file control.
- **Loudness on the delivered file.** ffmpeg's `-ac 2` mono→stereo upmix
  applies a −3 dB pan law *after* loudness matching (one pack went out ~4 dB
  quiet, biasing every answer toward clean); `pan=stereo|c0=c0|c1=c0`
  duplicates mono and EBU R128 then sums both channels (3 dB hot). Match on
  active-speech RMS, then measure the written file.
- Grade on **full-length** renders (clips hid the mechanical layer for weeks),
  keep packs short and targeted, re-listen a day later before locking a render
  mode, use one known-good player, and change one variable per pack.

## 19. Measurement laws [process]

- **The second-method law.** Before a number changes a decision, measure it
  again with an independent implementation. A breathiness measure (H1–H2)
  split clean from layered voices perfectly, until a second method disagreed
  by 6 dB on identical audio †; a perfect split on 7 voices across 12 measures
  is about what chance gives (p ≈ 0.06). Never report a split before the
  roster is complete.
- **Measure obedience** before an ear test of any curve edit (§11).
- **A failed control makes an experiment void, not null.** Record it as void.
  A null closes a door; a void closes nothing. One void result sat in our
  ledger as a finding for nine days.
- **Metrics and ears invert.** A buzz metric ranked the best-sounding decoder
  worst; a learned MOS predictor scored a clone above its source; a numeric
  gate passed wordless babble. Numbers rank and screen; only blind listening
  approves. Validate every gate on a known-bad example first.

## 20. The engine survey (August 2026) [process]

Before committing we surveyed 37 open TTS engines for speed (batch-1 real-time
factor on a modest GPU, from published measurements; vendor claims rejected),
licence and fine-tunability. None cleared all three bars. Our reading of the
licences at the time (check the current terms yourself):

| problem | engines |
|---|---|
| too slow for ≥ 50× real time | MegaTTS3, F5-TTS, dots.tts, VoxCPM2, GPT-SoVITS v4, DiFlow-TTS, DMOSpeech2, OmniVoice, Matcha-TTS (at usable quality), Flamed-TTS, Chatterbox, XTTS |
| licence | F5-TTS weights CC-BY-NC; ZipVoice weights without a licence; XTTS-v2 non-commercial; Voxtral non-commercial; Supertonic OpenRAIL-M (restrictions follow downstream); Flamed-TTS no licence file; IndexTTS2's licence reaches model outputs; Fish Audio's terms bar training on outputs |
| cannot be fine-tuned to a voice | MegaTTS3 (voice encoder withheld), Supertonic (no training code) |

The most useful result: four families that removed or replaced the averaging
prosody predictor (Piper/VITS2, Matcha-TTS, ToucanTTS, Supertonic) are still
described as flat by listeners. An engine switch is not an automatic fix for
melody. Supertonic also shows a ~100M-parameter model can run fast at native
44.1 kHz, so the 24 kHz ceiling (§17) is a property of this stack, not of
small TTS.

## 21. Shorter lessons

- **Averaging destroys things**: an averaged style flattens melody and is an
  out-of-distribution input the decoder renders as artifacts; best-of-N
  selection is averaging by selection; burn-in is averaging by repetition.
  [Kokoro]
- **Pushing curves off the conditional mean ages the voice.** Prosody
  retrieval, melody restored to 1.49× real range, a sampled prosody head and a
  learned curve corrector all made voices sound older or cracked †. A
  regression model cannot be sharp; chasing lower L1 is the wrong target.
  [both]
- **Silent `except` blocks.** A bare `except` replaced a failing
  `maximum_path` call with soft attention, blending 5–14 phonemes into every
  frame; an `if key in raw:` guard skipped loading a whole style encoder for
  nine model versions. [code]
- **Voicepack dialects.** A style vector only means something to the model
  and extractor that produced it; a cross-dialect pairing gives a 28–44 s
  drone for a 4 s sentence. [Kokoro]
- **OOD texts must be pre-phonemized and long enough**, or `meldataset`'s
  sampling loop spins forever. [code]
- **Ops.** Training data on local disk, never a network volume. Never trust a
  printed `DONE`: check the GPU, the process and the log. Verify every upload
  by reading its size back before deleting anything; check archives with
  `gzip -t`; ship small logs too. Guards and watchdogs must know the run type,
  and a watcher must confirm a terminal state, never infer it from a missing
  answer. Pin torch and torchaudio as a matched pair. [both]
