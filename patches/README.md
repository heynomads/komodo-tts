# patches/

Small, surgical edits to the upstream training code. We do not vendor
StyleTTS2, kokoro or kikiri-tts; each patch is a script that edits your
checkout by **exact text match**, refuses to touch a file whose layout has
changed, keeps a `.bak`, and compile-checks the result.

Targets:

- **default track:** the official `yl4579/StyleTTS2` at
  `5cedc71c333f8d8b8551ca59378bdcc7af4c9529`. Only
  `instrument_slm_critic.py` is used there (`training/train_official.sh`
  applies it; it is the same edit our certified pipeline made).
- **Kokoro track:** `semidark/kikiri-tts` at
  `a12d0410e89841e6f3c09958ae5c072f90ae1d49`, whose `StyleTTS2/` submodule is
  `semidark/StyleTTS2` at `b1956da84bf4a6ccc88f2440078024f1c4bfec7d`. All
  three patches apply cleanly to that tree (checked on a copy of the files).

```bash
python patches/instrument_slm_critic.py <official StyleTTS2 checkout>   # default track

# Kokoro track
ST2=$KOMODO_WORK/kikiri/StyleTTS2
python patches/instrument_slm_critic.py   $ST2   # recommended for every run
python patches/strict_checkpoint_loader.py $ST2  # required before any stage-2 resume
python patches/vectorize_duration_mask.py $ST2   # optional, stage-2 speed
```

| patch | file | what it fixes | origin |
|---|---|---|---|
| `instrument_slm_critic.py` | `Modules/slmadv.py` | The SLM (WavLM) critic returns `None` and is skipped without a word when its length/batch filters reject every sample. We found three configurations where it never fired for a whole run. The patch prints `SLMADV_FIRED n=…` every 25 fires so you can gate on the **count** (see `docs/FINDINGS.md` §1). | our script, used on every run since the fix |
| `strict_checkpoint_loader.py` | `models.py` | `load_checkpoint` printed "`predictor loaded`" while loading **zero** tensors: stage-2 checkpoints prefix every key with `module.` and `strict=False` hid the mismatch. Every "resume" we ran trained a blank model. The patch strips the prefix, prints `n/m tensors matched`, and raises below 90 %. `training/smoke_train.sh` greps for its output. (`docs/FINDINGS.md` §2) | re-written for this release from the fix we deployed on our boxes (the original was an in-place edit). Verified by us on the stage-2 resume path (13/13 modules at 100 % †); not yet exercised on a fresh warm start from `kokoro_base.pth` — if it refuses there, the message names the module. |
| `vectorize_duration_mask.py` | `train_second.py` | The duration-target mask is built with a Python loop of tiny GPU writes, one host sync each. Replaced by one broadcast comparison with an identical result. On our German base, stage 2 sat at ~2 % GPU at 13–20 s/step; this loop was one of the per-step syncs (the per-clip style-encoder loop was another). We did not isolate the speed-up of this patch alone. | our script |

Not a patch, but the same class of fix: `render/render_voicepack.py`,
`german/render_german.py` and `vocoder_head/compat.py` convert weight-norm
names between kikiri's new `parametrizations` API and the pip `kokoro`
package's old `weight_g/weight_v` API and assert what loaded
(`docs/FINDINGS.md` §3).
