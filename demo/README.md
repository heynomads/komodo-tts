# The public demo voice

Komodo's demo voice is the **default engine** (official StyleTTS2-LibriTTS checkpoint + the champion recipe)
fine-tuned on **one reader of Hi-Fi TTS** (NVIDIA, [OpenSLR 109](https://openslr.org/109), CC-BY-4.0; the audio
comes from public-domain LibriVox recordings). It was trained by running the published runner
`training/train_official.sh --hifitts`, unchanged, through `komodo_box.sh` in this folder.

## What was trained

| | |
|---|---|
| Data | Hi-Fi TTS reader 6097, `clean` subset, largest books first: 2,401 clips of 2.5-11.5 s, **150 min**; 2,375 train / 20 val / 6 dropped by the phoneme check; official transcripts |
| Fetch | the Hugging Face mirror `MikhailT/hifi-tts`, every clip verified against NVIDIA's manifests (39,523 of 39,523 present) |
| Base | `yl4579/StyleTTS2-LibriTTS` @ `3aa7ba7f` (`epochs_2nd_00020.pth`), StyleTTS2 code @ `5cedc71c` |
| Recipe | stage 2 only, batch 2, max_len 260, diffusion from epoch 2, joint (SLM critic) from epoch 4, critic min/max 120/160 frames, batch share 1.0, scale 0.03, `LAMBDA_F0` 2.5 |
| Hardware | 1x A100-SXM4-40GB (Lambda), 17-23 GB used, GPU 58-88 % busy |
| Time per epoch | about 10 min before diffusion, 14-15 min with diffusion, **about 23 min** once the critic runs |
| Epochs | **16 of 20** fit the 5.6 h training budget; the runner then renders from the newest complete checkpoint (epoch 16) |
| Cost | about $11.60 for the whole box (5 h 50 min, setup to upload) |

**The critic fired on every joint step:** 14,751 fires in 14,764 joint-training steps (591 log lines, one per
25 fires). The total sits under the runner's 1,000-line warning only because this run is short (2,375 clips, 12
joint epochs), not because anything filtered the critic out. An earlier draft of this page blamed the short
clips; the log says otherwise.

## Renders

`render/komodo_session.py` (the champion renderer, now `PRESET=calm`: sacrificial sentence zero, per-sentence
seed, matched styles, pitch-centre lock) rendered six texts with short gaps (`GAP_SENT_S=0.45`) and one calm piece with the default
meditation pacing. Texts: `texts/`.

- **Speed:** a 29.6 s probe rendered in 1.3 s on the A100, about **23x real time**.
- **Word accuracy** (faster-whisper medium.en, WER against the script): **100 % on every text.** The assistant
  text scores 13.8 % WER only because Whisper writes "seven forty" as "7.40".
- **Per-epoch probes:** 100 % word accuracy at epochs 1, 3, 4 and 5, and one word missed at epoch 2. The voice
  stays intelligible through training.
- **Melody** on the calm piece: pitch-centre drift of 4.35 Hz between sentences (centres 120-133 Hz).
- **Safety:** no loud bursts in any render (`gates/burst_gate.py`).

## Melody: what the listening test found, and what we changed

The first listen (the owner's, 26 Nov): every text sounded alike and slightly monotone. Measured against the real
reader (pitch spread = std of voiced F0 in semitones over the 6 narration texts; `demo/melody_metrics.py`, the
reader's groups from `demo/real_reader_groups.py`):

| renders | pitch spread | word accuracy | loud bursts |
|---|---|---|---|
| the real reader (6 groups of held-out clips) | **4.44** | - | - |
| champion renderer, pitch lock on (`PRESET=calm`) | 3.31 | 100 % | none |
| pitch lock off | 3.38 | 100 % | none |
| lock off + `PITCH_RANGE=1.25` (**`PRESET=natural`, the new default**) | **3.69** | 100 % | none |
| lock off + `PITCH_RANGE=1.4` | 3.92 | 100 % | none |
| lock off + `PITCH_RANGE=1.55` | 3.89 (no wider: the decoder stops following) | 100 % | none |
| `BETA=0.9` + `ESCALE` 1.5 or 2 | 5.6-6.2, but broken | 92.8 % (whole sentences dropped) | **4 of 6 texts** |

(Word accuracy leaves out Whisper's digits for "seven forty" and "five thirty", as above.) The lock was not the
cause: the fine-tune itself predicts a narrower melody than the reader speaks, and one audiobook narrator reading
one book gives it one register. `PITCH_RANGE` widens each sentence's contour at render time; `PRESET=natural`
(lock off, 1.25) is now the renderer's default and `PRESET=calm` reproduces the certified meditation renderer
exactly. The packed release folder (inference weights, config, 400 reference clips) was re-rendered on a fresh
box and matched the test render byte for byte.

Blind comparison against commercial voices: pending.

## Reproduce it

On any Linux box with one 40 GB+ NVIDIA GPU: put this folder's `fetch_6097.py`, `texts/` and NVIDIA's 6097
manifests (`6097_manifest_clean_*.json` from OpenSLR 109) next to a copy of this repo in `~/kit` (see
`komodo_box.sh`), then run `bash ~/kit/komodo_box.sh`. Or call the runner directly on your own copy of Hi-Fi TTS:

```bash
KOMODO_WORK=$HOME/kw VOICE=komodo HIFI_MINUTES=150 TRAIN_TIMEOUT_H=5.6 \
  bash training/train_official.sh --hifitts /path/to/hi_fi_tts_v0 6097
```

Credit: Hi-Fi TTS dataset by NVIDIA (Bakhturina et al., 2021), CC-BY-4.0, see `HIFITTS_LICENSE.txt`. Base model:
StyleTTS 2 (Li et al., 2023), MIT code; LibriTTS weights used with an open-access speaker.
