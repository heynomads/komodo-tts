# Clone a voice with Komodo

From recordings of one person to a rendered, gated, long-form voice on the
default engine: a fine-tune of the official StyleTTS2-LibriTTS checkpoint
with our champion recipe. Every rule here is here because breaking it cost
us a training run. († = a number measured on our internal voices; see the
README. The Kokoro-82M path is Appendix A.)

**In short**

1. **Record** 1–3 hours of yourself reading, in a small, soft, quiet room: raw WAV, every "enhancement" off, no
   music, natural breaths. A quiet room matters more than an expensive microphone (§1).
2. **Check the noise before you spend anything:** `python gates/snr_gate.py recordings/` must report 46 dB or more.
   In ten trainings, every voice from recordings above 47 dB came out clean and every one below 44 dB buzzed (§1–2).
3. **Cut and check** the recordings: clips of 2.5–11.5 s with transcripts, bad takes dropped (§3–4).
4. **Train** on one rented NVIDIA GPU with `training/train_official.sh`: about 5 hours and $10 on an A100 (§5, §10).
5. **Pick the best epoch by ear** (§7), **turn it into a Komodo voice** and use it like the six built-in ones (§8):
   `komodo say "Hello." -v ./myvoice`

```
recordings ─► SCREEN (SNR ≥ 46 dB) ─► corpus (split 2.5–11.5 s + transcribe) ─► SCREEN (music, purity, ear)
           ─► one GPU: train_official.sh = pinned upstream + base ─► espeak prep ─► champion config
              ─► critic instrumented ─► train_second only (stage 1 skipped) ─► probe every epoch
              ─► critic fire gate ─► REFCAP 400 ─► final renders ─► burst report
           ─► pick the epoch (gates + blind ear) ─► tools/export_voice.py ─► komodo say -v ./myvoice ─► QA
```

## 0. Before you start

**Rights.** Clone only a voice you have the right to clone: your own, a
consenting speaker under a written agreement, or a dataset whose licence
permits it (e.g. Hi-Fi TTS, CC BY 4.0, built from public-domain LibriVox
recordings). The base weights' terms: commercial use is fine with
open-access speakers; otherwise state clearly that the speech is synthetic.
Disclose synthetic speech either way.

**One real human speaker, first-generation recordings.** Five of five clones
trained on TTS-generated corpora came out worse than their sources in one
batch †, and copies of copies lose air. Treat synthetic training audio as a
risk you have to justify.

**What you need**

- a Linux box with one NVIDIA GPU (we used an A100-40GB: batch 2 at
  `max_len` 260 fits), `git`, `ffmpeg` and `espeak-ng` from your package
  manager (espeak-ng is GPLv3 and is not bundled). The pinned torch 2.0.1
  needs Python 3.8-3.11: the runner uses one if the box has it, and on newer
  images (Ubuntu 24.04 ships 3.12) fetches Python 3.10 with `uv` by itself;
- this repo; `training/train_official.sh` clones `yl4579/StyleTTS2` at
  `5cedc71c` and downloads `Models/LibriTTS/{epochs_2nd_00020.pth,config.yml}`
  from `yl4579/StyleTTS2-LibriTTS` at revision `3aa7ba7f`;
- your recordings, and a quiet hour to listen.

## 1. Data rules

| rule | value | why |
|---|---|---|
| speakers | **one real person** | see above |
| amount | **1–3 h** of clean, in-register speech | clean clones came from ~1.3 h † and ~3.5 h †; a 6.5 h corpus still carried the mechanical layer †. Size is a small axis, not the lever. The pipeline refuses fewer than 500 transcribed clips and needs more than 400 usable lines (every run of ours that worked had 618–962 †). *Superseded:* the Kokoro-era "90 min minimum, ~4.5 h plenty" (`docs/FINDINGS.md` §9) |
| noise | **source SNR ≥ 46 dB** (`gates/snr_gate.py`, on the original recordings) | on 10 fine-tunes, sources below 44 dB all buzzed and sources above 47 dB were clean, no overlap †. The microphone did not predict the outcome; measured noise did |
| sample rate | native ≥ 24 kHz; keep the originals | the pipeline converts once, internally; every extra conversion costs air |
| music | **none, anywhere** | a batch labelled music-free had music in ~20 % of clips and 124 music-only clips with hallucinated transcripts †: the model learned text → music |
| clip length | **2.5–11.5 s** | the certified splitter's range (§3) |
| transcripts | the dataset's own if it has them; otherwise Whisper large-v3, keep clips with ≥ 3 words | the certified pipeline. If you cut with `tools/cut_and_transcribe.py`, keep mean log-prob ≥ −0.9: −0.7 silently deletes stretched, slow words |
| clipping | drop clipped clips (peak ≥ 0.999 in the Hi-Fi TTS prep) | print a metric's distribution on *your* voice before trusting a threshold: a filter tuned on another voice once removed 65 % of a louder speaker's clips † |
| register | **record the way the voice should sound** | the clone reproduces the pace, melody and articulation in its clips; narration slowed down 15 % taught a German voice fast speech played slowly † |
| breaths | natural, audible breaths | clones trained without them sounded less human |
| mispronunciations | drop the clip | you cannot fix pronunciation at render time |

**If you are recording:** a dynamic or large-diaphragm mic, raw 48 kHz /
24-bit WAV, every enhancement off (no high-pass, compressor or enhancer; in a
browser recorder set `echoCancellation`, `noiseSuppression` and
`autoGainControl` to false), a small soft room (reverb is not removable
afterwards), 10 s of room tone per session for the SNR check, peaks well
below clipping. Misread a line? Pause two seconds and reread the whole line;
the splitter turns the pause into a boundary and you can drop the bad clip.

## 2. Screen the source (before you rent anything)

```bash
python gates/snr_gate.py /data/recordings          # >= 46 dB, on ORIGINAL audio
```

`snr_gate.py` re-implements our measurement; calibrate it with
`--calibrate known_clean/ known_noisy/` before trusting the 46 dB line. A
pass means worth a GPU, never will be clean. Below the line, denoising is not
a proven rescue: one below-gate corpus stayed below the gate after
denoising †.

## 3. Build the corpus

```bash
python training/official_corpus.py raw --src /data/recordings --out $KOMODO_WORK/work --prefix myvoice
#   or: hifitts --root /data/hi_fi_tts_v0 --reader 6097 --minutes 150   (dataset transcripts)
#   or: jsonl   --corpus /data/myvoice_corpus                             (tools/cut_and_transcribe.py output)
```

`raw` reproduces the certified splitter exactly: 24 kHz mono, 20 ms frames,
a frame is silent below 3× the 5th-percentile frame RMS, a boundary after
560 ms of silence, segments under 2.5 s dropped, segments over 11.5 s cut
into 8 s pieces (hard cuts that can split a word), then Whisper large-v3
with clips of fewer than 3 words deleted. Every clip is named
`<prefix>_NNNNN.wav`; the prefix is a provenance fence (the renderer only
uses reference clips that carry it). `train_official.sh --raw` runs this step
for you.

## 4. Screen the corpus

```bash
pip install panns-inference resemblyzer
python tools/corpus_trial.py $KOMODO_WORK/work --report trial.tsv   # music > 0.3, speaker similarity < 0.75
# listen to 8-12 flagged clips and a few clean ones, then:
python tools/corpus_trial.py $KOMODO_WORK/work --apply
```

- **Ear-gate every filter.** Listen to flagged clips before deleting, and to
  a gate's rejects whenever you point it at a new kind of source.
- The slip detector (`gates/slip_detect.py`) is for synthetic corpora only:
  on one real voice it false-rejected 46 % of clips †.
- **Optional: denoise the diet, never the render.** The model learns its
  diet's noise floor and synthesises it; post-render denoising measured a 1 %
  change †. DeepFilterNet over every kept clip (then back to 24 kHz PCM16)
  won a blind A/B on one voice †. Always A/B against an unprocessed control.
  Do **not** bake a tone grade (warmth, levelling, compression) into the
  diet: one such grade damaged the voice and lost blind tests †. Clean
  sources like Hi-Fi TTS need no denoiser.

## 5. Train

```bash
export KOMODO_WORK=/root VOICE=myvoice
bash training/train_official.sh --prepared          # or --raw /data/recordings, --hifitts ..., --jsonl ...
```

What it does, in order (each step stops the run with a named failure):

1. **Environment:** a clean venv with `torch==2.0.1` + `torchaudio==2.0.2`
   (cu118) installed as a matched pair, era-matched packages
   (`transformers==4.46.3`, `numpy<2`, `phonemizer-fork`, `espeakng-loader`,
   `monotonic_align`, …), and an import gate run from `/tmp` that must
   print `deps ok … True`.
2. **Upstream, pinned:** `yl4579/StyleTTS2` at `5cedc71c…` and the
   LibriTTS base checkpoint + config at revision `3aa7ba7f…` (size-checked;
   the aligner, pitch extractor and PL-BERT weights ship inside the repo).
3. **Corpus** (§3) unless `--prepared`.
4. **Prep:** espeak phonemes (`en-us`, punctuation and stress kept), the
   official symbol table, lines with > 2 % unknown symbols dropped, 20
   validation lines, the official OOD texts → `PREP_OK`.
5. **Config:** the official LibriTTS config with only the champion
   overrides → `CFG_OK`:

   | key | value |
   |---|---|
   | `pretrained_model` | the official `epochs_2nd_00020.pth`, `load_only_params: true` |
   | `second_stage_load_pretrained` | `true` |
   | `epochs_2nd` / `batch_size` / `max_len` / `save_freq` | 20 / 2 / 260 / 1 |
   | `diff_epoch` / `joint_epoch` | 2 / 4 |
   | `slmadv_params` | `min_len` 120, `max_len` 160, `batch_percentage` 1.0, `scale` 0.03 |
   | `lambda_F0` | 2.5 |

6. **Critic made observable:** `patches/instrument_slm_critic.py` prints
   `SLMADV_FIRED n=…` every 25 critic steps.
7. **Stage 1 is skipped.** With `second_stage_load_pretrained: true` and
   `pretrained_model` set, `train_second.py` loads the official checkpoint
   directly and never reads `first_stage.pth`. The script still copies the
   checkpoint to `<log_dir>/first_stage.pth`, as our certified pipeline did,
   and runs **`train_second.py` only**. Identity is learned in stage 2: the
   style encoder and decoder train from `joint_epoch` (4)
   (`train_second.py:469`), diffusion from epoch 2, and the text encoder never
   (`docs/FINDINGS.md` §14). *The Kokoro rule "warm starts must run stage 1"
   applies to the Kokoro track only.*
8. **Render-early probes:** a watcher renders `render/texts/probe_en.txt`
   from every new checkpoint into `$KOMODO_WORK/rend/probe_epoch_2nd_000NN/`.
   Listen to the first one immediately: a model that cannot speak at epoch 1
   will not speak at epoch 10.
9. **Critic guard:** if no `SLMADV_FIRED` line appears within
   `CRITIC_GUARD_MIN` (45) minutes after joint training began, training is
   stopped. After training: zero fire lines fails the run
   (`CRITIC_DEAD`); fewer than 1,000 lines logs `CRITIC_LOW_FIRES`. One
   run that fired 93 times looked alive but had ~2 % of the dose of the first
   run that audibly improved (4,851) †.
10. **Checkpoint pick:** the newest, unless a crash truncated it (< 90 % of
    the previous one's size). A crashed run ships its checkpoint and logs and
    skips the final renders.
11. **REFCAP 400:** final renders take style references only from the first
    400 clips (`work/metadata_refs.json`; the full list is kept).
12. **Final renders + burst report:** `RENDER_TEXTS` through
    `render/komodo_session.py`, then `gates/burst_gate.py` (frame RMS > 0.5
    for ≥ 100 ms) on every file before anyone listens.

Set `KOMODO_SHIP_CMD` to copy every checkpoint, probe, render and log off the
box as it lands (it must exit 0 only after a verified copy). Change recipe
values only one at a time, and only with a blind comparison against the
champion.

## 6. Watch the run

1. **The critic fires, in the thousands.** It starts at `joint_epoch`.
2. **Probes every epoch.** Quality is not monotonic: keep every epoch until
   the ear has picked.
3. **Operating rules that each cost us a night:** training data on the box's
   local disk (a network volume turned 15 s steps into 100 s †); never trust
   a printed `DONE` (check the GPU, the process and a growing log); run under
   `nohup`/systemd, not an SSH session; verify every copy before deleting
   anything.

## 7. Pick the epoch

Render the same long script from each candidate (`render/komodo_session.py`,
§8) and run the gates. Each catches a different failure; none is a quality
verdict:

| gate | catches |
|---|---|
| `gates/burst_gate.py` | loud sustained bursts (protect the listener first) |
| `gates/numeric_gate.py` | drones, silence, clipping, no harmonic structure |
| `gates/asr_gate.py --model large-v3` | missing or garbled words |
| `gates/voice_gate.py ref.wav cand.wav` | a different voice (pitch moved > 1.5 st) or a dead / wild melody |
| `gates/flow_metrics.py` | rhythm drifting away from the speaker's own |

Then the only gate that grades: a **blind** listen (`tools/blind_pack.py`)
on full-length renders, with a real clip as anchor and one byte-identical
duplicate as a control. Re-listen a day later before locking anything.
Hygiene rules: `docs/FINDINGS.md` §18.

## 8. Render

```bash
CKPT=$KOMODO_WORK/tr/logs/epoch_2nd_000NN.pth CFG=$KOMODO_WORK/tr/config.yml \
METADATA=$KOMODO_WORK/work/metadata_refs.json CLIPS_DIR=$KOMODO_WORK/work/originals \
REF_PREFIX=myvoice_ ST2DIR=$KOMODO_WORK/st2 SESSION_TXT=script.txt OUT=out/ \
$KOMODO_WORK/venv_official/bin/python render/komodo_session.py
```

The renderer, exactly (`docs/MELODY.md` §3): sacrificial sentence zero; one
`md5(sentence)`-seeded style draw per sentence (10 diffusion steps,
`embedding_scale` 1); reference = ½ the best word-matched corpus clip + ½ the
longest clip, full 256-dim vectors (never recombine halves); `alpha 0.3`,
`beta 0.7`; additive pitch-centre lock to the first real sentence (not
neutral: it moved two voices +0.8 and +2.8 semitones above their sources †);
5 ms / 100 ms fades; digital-silence gaps of 2 / 3 / 6 s (`GAP_SENT_S`,
`GAP_OPEN_S`, `GAP_CUE_S`); `Pause.` lines become silence. The default gaps
suit slow, guided reading; for narration and dialogue use
`GAP_SENT_S=0.45 GAP_OPEN_S=0.3 GAP_CUE_S=1.2`. Change one assembly variable
per render, or you cannot tell what the ear rejected.

### Make it a Komodo voice

Add `VOICEPACK=myvoice.voicepack.pt` to the render command above once: the renderer then saves the reference style of
every clip in that file. Then, in this repo, with `pip install komodo-tts pyloudnorm`:

```bash
python tools/export_voice.py --ckpt $KOMODO_WORK/tr/logs/epoch_2nd_000NN.pth --config $KOMODO_WORK/tr/config.yml \
    --voicepack myvoice.voicepack.pt --name myvoice --espeak en-us --out myvoice
komodo say "Hello, this is my own voice." -v ./myvoice
```

`--espeak` must be the language the voice was trained with (`en-gb` if you prepared a British voice that way). The
export keeps what speaking needs, checks every tensor, sets the loudness and measures the voice's pitch centre. The
`myvoice` folder (three files, about 220 MB) works on any computer with komodo-tts, without a graphics card:
`komodo say`, `--style steady` or `calm`, the Python API and `komodo serve` all take its path where a voice name goes.

## 9. QA every render you ship

```bash
python gates/burst_gate.py out/session.wav
python gates/asr_gate.py --model large-v3 @script.txt out/session.wav
```

Transcribe the whole render and diff it word by word against the script;
our best build measured 0 missing words out of 1,029 †. Keep the report with
the audio.

## 10. Time and cost

| job | what we measured |
|---|---|
| default track, 1.1–1.8k clips, 20 epochs, one A100-40GB | ~4.5–5 h; about $6–10 at the prices we paid † |

Budget about **$10 per voice** plus a pilot listen. A larger corpus takes
proportionally longer per epoch; the critic guard is armed by the schedule,
not the clock, so it scales with it.

## 11. Running it elsewhere

`jobs/modal_train.py` is the same recipe as a Modal app (prep on CPU, then
one A100 with a hard timeout as the cost cap). Our own certified pipeline was
a frozen launcher → boot pair in which every GPU job was a parameter set and
the boot script was never edited per run. What it enforced, and what
`train_official.sh` keeps: preflight every download before paying for
anything; an import gate before training; a fresh, empty corpus folder per
build; a provenance check on every clip name; `gzip -t` before trusting any
archive; ship small logs as well as checkpoints and verify each copy by
reading its size back; a crashed run ships its evidence and skips renders;
watchdogs measure stalls (re-stamped on every unit of progress), not wall
time; and a box only terminates itself after a verified copy, and only the
instance it recorded at launch.

## 12. The six built-in voices

willow, heron, granite, basalt, timber and maple were each trained with this recipe on one Hi-Fi TTS reader
(CC BY 4.0: volunteers reading public-domain books at home) and exported with `tools/export_voice.py`. Their
recordings passed the noise check, but they are home recordings, not studio ones. See `WEIGHTS.md`.

---

## Appendix A — the Kokoro track (Kokoro-82M, 82M parameters)

Use it if you want the small engine, a German voice (from our German base,
`docs/GERMAN.md`), or the vocoder head (`docs/VOCODER_HEAD.md`). Kokoro-82M
voices carry a faint buzz in quiet passages that the official weights do
not; the head is the fix we found for it. Code: `semidark/kikiri-tts` at
`a12d0410` (its patched StyleTTS2 fork), misaki phonemes, Kokoro's 178-symbol
table.

```bash
export KOMODO_WORK=/root KOMODO_TRAIN_DIR=/data/myvoice
python tools/cut_and_transcribe.py --src /data/raw --out /data/myvoice_corpus \
    --language en --merge-gap 0.35 --min-logprob -0.9 --device cuda
python gates/snr_gate.py /data/raw && python tools/corpus_trial.py /data/myvoice_corpus --report trial.tsv
bash training/setup_box.sh                           # kikiri-tts @ a12d0410, torch 2.6, import gate
python patches/instrument_slm_critic.py $KOMODO_WORK/kikiri/StyleTTS2
python training/prep_corpus.py --corpus /data/myvoice_corpus --out $KOMODO_TRAIN_DIR --kikiri $KOMODO_WORK/kikiri
python training/convert_kokoro_base.py --out $KOMODO_TRAIN_DIR/kokoro_base.pth
bash training/pilot.sh && bash training/train.sh     # stage 1 + stage 2, probe every epoch
```

Differences from the default track:

- **Warm starts must run stage 1.** This track starts from converted Kokoro
  weights, and identity is shaped in stage 1: a stage-2-only clone came out
  as a different, faster-speaking person (243 Hz against a 209 Hz speaker †).
- **Cutting.** `--merge-gap` decides when two stretches of speech share a
  clip. Derive it from your speaker: one speaker paused ~0.5 s inside
  sentences, the default gap split before final consonants, the fragments
  were dropped, and the clone learned to swallow word endings; 0.70 s fixed
  it †.
- **Prep** (`training/prep_corpus.py`) fades every clip edge (30 ms) and
  appends 150 ms of true silence (a hard cut at clip ends is learned and
  replayed as a click/buzz), phonemizes with misaki, keeps only Kokoro's 178
  symbols. Render with the same G2P dialect you trained with.
- **Recipe** (`configs/komodo_melody.yml`): style diffusion and joint
  training on (`lambda_diff` / `lambda_sty` 1.0, diffusion from epoch 2, joint
  from 4), batch 4, critic knobs as on the default track. `pilot.sh` proves in
  ~10 minutes that both stages save, the `Sty` and `Diff` losses are non-zero
  and a probe is speech. Only `PILOT_PASS` clears the full run.
- **Pick the epoch** with a voicepack per checkpoint (two-checkpoint form:
  the style encoder from stage 1, because stage 2 drifts it). Never pair a
  voicepack with a checkpoint or renderer of another dialect: the signature
  is a 28–44 s drone for a 4 s sentence.

  ```bash
  python $KOMODO_WORK/kikiri/scripts/extract_voicepack.py \
    --model logs/komodo/epoch_2nd_0000N.pth --style-encoder-model logs/komodo/first_stage.pth \
    --audio-dir /data/myvoice/wavs --output vpN.pt --num-samples 60 --device cpu
  python render/render_voicepack.py logs/komodo/epoch_2nd_0000N.pth vpN.pt epN.wav \
    --text-file render/texts/long_form_en.txt
  ```

- **Optional vocoder head** for the Kokoro buzz (`docs/VOCODER_HEAD.md`):
  `bash vocoder_head/marry.sh <stage2.pth> <first_stage.pth> <train_list.txt> <wavs/> kvhead_universal_50k.pt /data/marriage`.
  Use it with the voicepack renderer; it has not been validated with the
  melody renderer.
- **Melody render:** `render/komodo_render.py` (Kokoro track only;
  `docs/MELODY.md` §4). Render at `--speed 1.0` if the voice was trained on
  already-slow speech.
- **Resuming stage 2:** apply `patches/strict_checkpoint_loader.py` first and
  run `training/smoke_train.sh`; the resume path is where a loader once
  loaded nothing while reporting success.
- **Cost:** a melody-config clone (~630 lines, 10 + 10 epochs, batch 4, one
  A40) ran overnight for about $5 †; a head marriage (~15k steps, batch 16) is
  ~4.3 h on an L40S †. Stage 2 is latency-bound (GPU often near 0 % between
  bursts): judge progress by steps, and a cheaper 48 GB card is fine.
