# Melody: keeping long-form speech alive

A fine-tuned StyleTTS2-family voice can sound good on one line and still
fall into one repeated tune over a page. This document explains why, what
Komodo does about it on the training side and at render time, exactly what
the champion renderer does, and what did not work.

Tags: **[official]** default track, **[Kokoro]** Kokoro track, **†** measured
on internal voices (see the README).

## 1. Why these voices go flat

A voice is conditioned on a 256-dimensional **style vector**: dims `0:128`
(acoustic half) drive the decoder (timbre, who is speaking), dims `128:256`
(prosodic half) drive the duration, pitch and energy predictors (how they
speak). Four things flatten the melody:

1. **One averaged style for every sentence.** A Kokoro voicepack averages
   many clips. Timbre survives averaging; melody does not. The StyleTTS 2
   paper's own ablation ranks per-utterance style sampling as its largest
   single quality factor.
2. **A dead style engine.** StyleTTS2 trains a diffusion model that samples a
   fresh, text-conditioned style per sentence. Kokoro-82M ships without it,
   and the public Kokoro fine-tune recipe trains with it off
   (`lambda_diff 0`, `lambda_sty 0`, `diff_epoch 999`). Upstream StyleTTS2's
   own fine-tune config switches it on only at epoch 10 of 50 and joint
   training at 30 (`docs/FINDINGS.md` §15).
3. **Mean-seeking losses.** Duration, pitch and energy are trained with
   L1-type losses; the optimum is the conditional mean: the average delivery.
4. **The corpus.** A corpus read in one fixed style teaches one style.

## 2. The training side

**Default track [official].** The official LibriTTS config keeps the style
diffusion and the SLM critic; our recipe makes sure they actually train
(`configs/styletts2_libritts/make_config.py`):

| key | value | why |
|---|---|---|
| `diff_epoch` / `joint_epoch` | 2 / 4 of 20 | diffusion and the critic train for most of the run |
| `slmadv_params` | min 120, max 160, `batch_percentage` 1.0, `scale` 0.03 | the critic fires (`docs/FINDINGS.md` §1); 0.03 beat 0.01 blind † |
| `lambda_F0` | **2.5** (upstream 1.0) | the melody dial: won a blind triple, pitch travel 99.5 vs a source range of 96–106 and 81.4 at 1.0 † (`docs/FINDINGS.md` §10) |

**Kokoro track [Kokoro].** `configs/komodo_melody.yml` turns the style
engine back on in the kikiri-tts recipe:

| key | kikiri-tts default | Komodo |
|---|---|---|
| `lambda_diff` / `lambda_sty` | 0.0 / 0.0 | **1.0 / 1.0** |
| `diff_epoch` / `joint_epoch` | 999 / 3 | **2 / 4** |

Measured on one single-speaker clone (~630 lines, 10 + 10 epochs) †: the
prosodic style norm rose from 0.35 (collapsed, too small to steer anything) to
**2.07**; pitch travel reached 46.1 at epoch 8 against 49.2 for the reference
recording. On a German clone † the local long/short duration contrast rose
from 0.11 to 0.25 (real speech: 0.45) and word-duration correlation from 0.70
to 0.82. Melody training does not fix texture: on one bright voice trained
from synthetic audio the decoder's buzz grew with training †.

## 3. The champion renderer (default track): `render/komodo_session.py`

This is the renderer our certified pipeline used for every probe and every
final render. It was released with names, comments and paths changed and
the logic untouched. Per script:

1. **Split** at `.`, `!`, `?`. A line that is only `Pause.` becomes
   `GAP_CUE_S` seconds of silence, never speech.
2. **Sacrificial sentence zero.** A fixed throwaway sentence is rendered
   first and discarded, then the pitch target is cleared, so the first *real*
   sentence sets it. Standing best practice on this track: the first sentence
   a cold engine renders carried 2.6× the session's median buzz in one
   measurement †. (An earlier blind test of the warm-up as a cure for a
   first-word artifact heard no difference, so it is insurance, not a fix.)
3. **One deterministic style draw per sentence.**
   `torch.manual_seed(md5(sentence))`, then the diffusion sampler (ADPM2,
   Karras σ 0.0001–3.0, ρ 9, **10 steps**, `embedding_scale` **1**). Renders
   are reproducible and A/B-comparable (§16 of the findings explains the side
   effects and the seed as an identity dial).
4. **Matched reference style, full vectors.** For each sentence, the corpus
   clip whose words best overlap the sentence (Jaccard on lower-cased words)
   is encoded, and the reference is **½ that clip + ½ the anchor** (the
   largest reference file, i.e. the longest clip). Both are full 256-dim
   vectors. **Never recombine the halves** (acoustic from one source, prosodic
   from another): every half-mixing mode produced a flickering,
   bad-connection artifact (the `glue` and `split` modes are kept only for
   reproducibility). Sentence-to-sentence voice shifts are fixed by purging
   the reference pool (`tools/corpus_trial.py`), not by vector surgery.
   References are fenced by file-name prefix (`REF_PREFIX`) and, for final
   renders, capped to the first 400 clips (**REFCAP 400**).
5. **Blend.** `alpha 0.3`: acoustic half = 0.3 sampled + 0.7 reference.
   `beta 0.7`: prosodic half = 0.7 sampled + 0.3 reference. These are the
   values every verdict in our record graded; change them only with a new
   blind pass.
6. **Pitch-centre lock.** The median predicted F0 (frames above 30 Hz) of the
   first real sentence is the target; every later sentence's whole predicted
   curve is shifted by (target − its own median), additively, before the
   decoder. Differences in pitch *centre between sentences* are heard as if
   the text was recorded on different days; movement *within* a sentence is
   what sounds alive, and the lock leaves it alone. **It is not neutral:** it
   anchors the session to the first sentence's predicted register, which can
   sit above the voice's own source. We measured +0.8 and +2.8 semitones on
   two voices † (rendering the second back down did not change how it was
   judged). It has no off switch in the certified renderer.
7. **Assembly.** Each sentence gets a 5 ms fade-in and a 100 ms fade-out
   (fades of 120 ms and more were heard as cut-off letters). Gaps are digital
   silence, never room tone (a quiet noise bed under the voice was heard as
   rain or a bad microphone): `GAP_OPEN_S` 3 s after the first sentence,
   `GAP_CUE_S` 6 s after a sentence containing *breathe / breath / inhale /
   exhale* and for `Pause.` lines, `GAP_SENT_S` 2 s otherwise. All three are
   environment variables. The defaults suit slow, guided reading; for
   narration, explainers or dialogue use about 0.45 / 0.3 / 1.2 s.
8. **Report.** `session.wav` (peak-limited to 0.99), the anchor clip, and the
   sentence-centre drift: the standard deviation of per-sentence median F0
   over the first 40 sentences. With the lock on, an earlier version of this
   renderer measured 1.1–1.6 Hz on one voice †; problems start being audible
   around 9 Hz.

No automatic best-of-N exists in this renderer: one honest sample per
sentence. Re-rolling a sentence is legitimate only when a person picks the
take.

**Speed.** Sequential, one sentence at a time: 28.3× real time on one A100 †.
Batching sentences (a serving renderer, not in this repo) reached 107× at
batch 16 †.

## 4. The Kokoro-track renderer: `render/komodo_render.py`

Kokoro-82M checkpoints need kikiri-tts's 178-symbol table and misaki
phonemes, so they have their own renderer. It samples a style per sentence
(5 steps, `embedding_scale` 1.5), carries half of the previous sentence's
style over (`t 0.5`), keeps timbre fixed (`alpha 0`), blends sampled prosody
70/30 with an anchor of ½ corpus average + ½ a random real clip, and locks
the pitch centre multiplicatively onto the median the speaker's real clips
produce through the same model. Measured on one Kokoro-track clone †:

| change | metric | before → after |
|---|---|---|
| per-sentence sampling instead of one averaged style | spread of sentence pitch centres | 1.79 → **7.68 Hz** |
| anchor = ½ average + ½ a real clip | our melody metric | **+27 %** |
| pitch-centre lock | sentence-centre drift | 9.42 → **0.07 Hz**, while mean within-sentence range rose 129 → 134 Hz |
| one sample instead of machine-picked best-of-N | blind score / pitch range | 9/10 vs 7/10 and 5/10; best-of-N shrank range 133 → 101 Hz |

In a blind test of three 52-second files the listener told all three apart
and preferred both melody renders over the source voice †. An averaged style
also measured as a buzz source: tonal energy in quiet frames 0.0010 with the
average vs 0.0005 with a sampled style †. Cost: 1.46× the compute of a flat
render on a laptop CPU †. `--best-of > 1` is refused unless `ALLOW_BESTOF=1`.

## 5. History and corrections

- **The warm-up sentence** was recorded as a null after one blind test aimed
  at a first-word artifact; it was later made unconditional in the certified
  renderer and is standing practice on the default track (§3 step 2).
- **Text-matched reference styles** were inaudible three times on a Kokoro
  clone whose style space had collapsed (norm 0.35); they are the core of the
  champion formula on the default track, where the style space is alive, and
  they also helped a rebuilt Kokoro-track German clone (opening-pitch spread
  10.2 → 15.0 Hz †). Whether they work depends on the model, not the idea.
- **Per sentence vs blocks.** In the Kokoro-track voicepack era, with
  short gaps between sentences, rendering 4–6-sentence blocks beat
  per-sentence rendering blind (fewer seams). The certified default-track
  renderer renders per sentence and joins sentences with deliberate silence,
  where a seam is a pause rather than a splice; grouping sentences into blocks
  there was rejected because it destroyed the pacing. `render/render_voicepack.py`
  (Kokoro probes) still renders 5-sentence blocks.
- **Older parameters.** Earlier notes list 12 ms fades, 5 ms / 250 ms fades
  and a 4 s paragraph gap; the certified code uses 5 ms / 100 ms and has no
  paragraph gap. The code is authoritative.

## 6. What did not work

| attempt | result |
|---|---|
| "Prosody gain": scale the prosodic half by ×g (Kokoro) | g = 2 moved median pitch 203 → 302 Hz (a different person); g ≥ 3 flattened pitch to a line † |
| Duration-only gain (all objective gates green, WER 0) | rejected by ear as unnatural; manipulating a collapsed style space surfaces artifacts where gates do not look |
| Best-of-N with an automatic judge | worse by ear, smaller range (§4) |
| Held-vowel micro-jitter (`JITTER=1`) | null |
| A learned predicted→real F0/energy corrector | the voice sounded decades older |
| Scaling melody at render time ×1.00 / 1.20 / 1.35 (default track) | indistinguishable; full restoration (×1.49) cracked the voice †. Flatness is about shape and timing, not range |
| Style-half recombination (`glue`, `split`) | flickering, bad-connection artifact |
| A noise / room-tone bed under the voice; per-chunk loudness EQ | heard as rain; raised the floor |
| Rendering a second voice's register by shifting the lock target | no change in how the layer was judged † |

## 7. How to use

Default track, after `training/train_official.sh`:

```bash
CKPT=$KOMODO_WORK/tr/logs/epoch_2nd_00019.pth CFG=$KOMODO_WORK/tr/config.yml \
METADATA=$KOMODO_WORK/work/metadata_refs.json CLIPS_DIR=$KOMODO_WORK/work/originals \
REF_PREFIX=myvoice_ ST2DIR=$KOMODO_WORK/st2 SESSION_TXT=my_script.txt OUT=out/ \
GAP_SENT_S=0.45 GAP_OPEN_S=0.3 GAP_CUE_S=1.2 \
$KOMODO_WORK/venv_official/bin/python render/komodo_session.py
python gates/burst_gate.py out/session.wav
python gates/asr_gate.py --model large-v3 @my_script.txt out/session.wav
```

Kokoro track:

```bash
python render/komodo_render.py --kikiri $KOMODO_WORK/kikiri --config /data/myvoice/config.yml \
  --ckpt $KOMODO_WORK/kikiri/StyleTTS2/logs/komodo/epoch_2nd_00004.pth \
  --refs /data/myvoice/wavs --script render/texts/long_form_en.txt --out out/ --baseline
```

`--baseline` also writes the flat render for an A/B; `melody_report.json`
holds `centre_variation_hz` (near zero with the lock) and `range_mean_hz`
(should not fall). Make every A/B blind with `tools/blind_pack.py`.
