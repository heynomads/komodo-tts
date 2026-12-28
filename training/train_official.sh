#!/bin/bash
# =============================================================================
# Komodo default track: train one voice on the official StyleTTS2-LibriTTS
# checkpoint with the champion recipe, then render it. Provider-neutral: run
# it on any Linux box with one NVIDIA GPU (we used an A100-40GB), as root or
# with sudo for apt. It reproduces our certified pipeline step by step; only
# the cloud plumbing (signed links, self-termination) is left out. Bring your
# own copy-off-the-box command via KOMODO_SHIP_CMD.
#
#   1. venv: torch 2.0.1 + torchaudio 2.0.2 (cu118), era-matched deps, import gate
#   2. upstream: yl4579/StyleTTS2 @ ST2_COMMIT; base weights + config from
#      yl4579/StyleTTS2-LibriTTS @ BASE_REV (epochs_2nd_00020.pth)
#   3. corpus: training/official_corpus.py (raw | hifitts | jsonl), or --prepared
#   4. prep: espeak phonemes (configs/styletts2_libritts/prep_espeak.py) -> PREP_OK
#   5. config: champion recipe (configs/styletts2_libritts/make_config.py) -> CFG_OK
#   6. critic made observable: patches/instrument_slm_critic.py (SLMADV_FIRED)
#   7. base checkpoint copied to <log_dir>/first_stage.pth; train_second.py ONLY
#      (second_stage_load_pretrained=true: stage 1 is skipped on this track)
#   8. render-early watcher: probe sentences rendered from every new checkpoint
#   9. critic guard: abort when the critic has not fired CRITIC_GUARD_MIN
#      minutes after joint training began (schedule-aware); after training
#      fail on 0 fire lines, warn under 1,000 fire lines
#  10. pick the newest checkpoint unless a crash truncated it; on a crash ship
#      the checkpoint and logs and skip the final renders
#  11. REFCAP: final renders take reference styles from the first REFCAP clips
#  12. final renders (render/komodo_session.py) + burst report
#
# Usage:
#   KOMODO_WORK=/root VOICE=myvoice bash training/train_official.sh --raw /data/recordings
#   KOMODO_WORK=/root VOICE=komodo  bash training/train_official.sh --hifitts /data/hi_fi_tts_v0 6097
#   KOMODO_WORK=/root VOICE=myvoice bash training/train_official.sh --jsonl /data/myvoice_corpus
#   KOMODO_WORK=/root VOICE=myvoice bash training/train_official.sh --prepared   # $KOMODO_WORK/work exists
#
# Environment (defaults = the champion recipe; change one thing at a time):
#   KOMODO_WORK        working folder (default $HOME): venv_official/, st2/, work/, tr/, rend/, logs
#   VOICE              clip-name prefix = provenance tag (letters/digits)            [required]
#   ESPEAK_LANG        en-us
#   EPOCHS_2ND=20 MAXLEN=260 LAMBDA_F0=2.5
#   SLM_MINLEN=120 SLM_MAXLEN=160 SLM_BP=1.0 SLM_SCALE=0.03
#   HIFI_MINUTES       150 (hifitts mode)     MIN_MINUTES 60   MIN_ROWS 500
#   REFCAP             400 (0 = use every clip as a style reference)
#   CRITIC_GUARD_MIN   45  minutes after joint training starts
#   TRAIN_TIMEOUT_H    24
#   MELODY_JUDGE       1 = the recovered melody judge (patches/pdisc_melody_judge.py), PDISC_LAMBDA 0.05, PDISC_START 1
#   RENDER_TEXTS       space-separated script files for the final renders
#                      (default: render/texts/long_form_en.txt)
#   RENDER_ENV         extra env for the final renders, e.g. "GAP_SENT_S=0.45 GAP_OPEN_S=0.3 GAP_CUE_S=1.2"
#   RENDER_ONLY_CKPT   render an existing checkpoint (e.g. a released one) and skip
#                      steps 4-10; the voice's training config.yml must be at
#                      $KOMODO_WORK/tr/config.yml and the corpus mode must rebuild
#                      the same corpus (its clips are the style references)
#   KOMODO_SHIP_CMD    command run with a file path appended for every checkpoint,
#                      probe, render and log (e.g. "rclone copy --checksum" plus a
#                      remote). It must exit 0 only after a verified copy.
#   ST2_COMMIT / BASE_REV  pins (defaults below)
# =============================================================================
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
W=${KOMODO_WORK:-$HOME}
VOICE=${VOICE:?set VOICE (clip-name prefix, letters/digits)}
[[ "$VOICE" =~ ^[A-Za-z0-9]+$ ]] || { echo "VOICE must be letters/digits"; exit 2; }
ESPEAK_LANG=${ESPEAK_LANG:-en-us}
ST2_COMMIT=${ST2_COMMIT:-5cedc71c333f8d8b8551ca59378bdcc7af4c9529}
BASE_REV=${BASE_REV:-3aa7ba7f8f275ec13dce21682a61494c35089e2a}
BASE_URL=https://huggingface.co/yl4579/StyleTTS2-LibriTTS/resolve/$BASE_REV/Models/LibriTTS
REFCAP=${REFCAP:-400}
GUARD_MIN=${CRITIC_GUARD_MIN:-45}
SHIP=${KOMODO_SHIP_CMD:-}
ST2=$W/st2; TR=$W/tr; WK=$W/work; REND=$W/rend
VENV=$W/venv_official; VPY=$VENV/bin/python
L=$W/train_official.log; S2LOG=$W/s2.log; WATCHLOG=$W/watch.log
mkdir -p "$W"
# renders of an earlier run are moved aside (never deleted) so stale probes or
# sessions cannot pass for this run's output
[ -d "$REND" ] && [ -n "$(ls -A "$REND" 2>/dev/null)" ] && mv "$REND" "$REND.prev.$(date -u +%Y%m%d%H%M%S)"
mkdir -p "$REND"
say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$L"; }
ship(){ [ -z "$SHIP" ] && return 0; [ -e "$1" ] || return 0
  # shellcheck disable=SC2086
  $SHIP "$1" || { say "SHIP_FAILED $1"; return 1; }; }
die(){ say "*** $* ***"; for f in "$L" "$S2LOG" "$WATCHLOG" "$TR/config.yml"; do ship "$f"; done; exit 1; }

MODE=${1:---prepared}
say "=== Komodo default track: voice=$VOICE lang=$ESPEAK_LANG mode=$MODE ==="

# ---- 1. environment ---------------------------------------------------------
if command -v apt-get >/dev/null; then
  SUDO=""; [ "$(id -u)" = "0" ] || SUDO="sudo"
  { $SUDO apt-get update -qq && $SUDO apt-get install -y -qq espeak-ng python3-venv python3-dev build-essential ffmpeg git; } > /dev/null 2>&1 \
    || say "apt-get failed (install espeak-ng, ffmpeg, git yourself)"
fi
command -v espeak-ng >/dev/null || die "ESPEAK_MISSING (GPLv3, install it from your package manager)"
# torch 2.0.1 ships wheels for Python 3.8-3.11 only. Newer images (Ubuntu 24.04 = 3.12)
# get a uv-managed Python 3.10 (uv itself from PyPI, in a helper venv). KOMODO_PYTHON overrides.
py_ok(){ "$1" -c 'import sys; sys.exit(0 if (3, 8) <= sys.version_info[:2] <= (3, 11) else 1)' 2>/dev/null; }
[ -x "$VPY" ] && ! py_ok "$VPY" && { say "existing venv is not Python 3.8-3.11: rebuilding"; rm -rf "$VENV"; }
if [ ! -x "$VPY" ]; then
  PYBIN=${KOMODO_PYTHON:-}
  if [ -z "$PYBIN" ]; then
    for c in python3.10 python3.11 python3; do command -v "$c" >/dev/null && py_ok "$c" && { PYBIN=$c; break; }; done
  fi
  if [ -n "$PYBIN" ]; then
    "$PYBIN" -m venv --clear "$VENV" || die VENV_FAIL
  else
    { python3 -m venv --clear "$W/uvenv" && "$W/uvenv/bin/pip" install -q uv && \
      "$W/uvenv/bin/uv" venv --seed --python 3.10 "$VENV"; } > "$W/uv.log" 2>&1 \
      || die "VENV_FAIL: no Python 3.8-3.11 found and uv could not fetch 3.10 (see $W/uv.log)"
  fi
  say "venv: $($VPY --version 2>&1)"
fi
$VPY -m pip install -q --upgrade pip setuptools wheel > "$W/pip.log" 2>&1
$VPY -m pip install -q torch==2.0.1 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118 >> "$W/pip.log" 2>&1
$VPY -m pip install -q soundfile librosa munch pyyaml einops einops-exts tqdm scipy nltk \
   phonemizer-fork espeakng-loader "transformers==4.46.3" "tokenizers<0.21" "accelerate<1.16" \
   matplotlib pandas pydub tensorboard defusedxml "numpy<2" faster-whisper soxr >> "$W/pip.log" 2>&1
$VPY -m pip install -q git+https://github.com/resemble-ai/monotonic_align.git >> "$W/pip.log" 2>&1
for a in 1 2; do   # a later package can replace torchaudio; reinstall the matched pair
  $VPY -m pip install -q torch==2.0.1 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118 >> "$W/pip.log" 2>&1
  (cd /tmp && $VPY -c "import torchaudio" 2>/dev/null) && break
  say "torchaudio retry $a"; sleep 20
done
DEPS=$(cd /tmp && $VPY -c "import torch,torchaudio,phonemizer,nltk,monotonic_align,defusedxml;print('deps ok',torch.__version__,torch.cuda.is_available())" 2>&1 | tail -1)
say "$DEPS"
[[ "$DEPS" == *"deps ok"*"True" ]] || { tail -8 "$W/pip.log" | tee -a "$L"; die DEPS_FAIL; }

# ---- 2. upstream code + base weights (pinned) --------------------------------
[ -d "$ST2/.git" ] || git clone -q https://github.com/yl4579/StyleTTS2.git "$ST2" || die CLONE_FAIL
(cd "$ST2" && git fetch -q origin && git checkout -q "$ST2_COMMIT") || die "CHECKOUT_FAIL $ST2_COMMIT"
mkdir -p "$ST2/Models/LibriTTS"
for f in config.yml epochs_2nd_00020.pth; do
  [ -s "$ST2/Models/LibriTTS/$f" ] || curl -sL --fail --retry 3 -o "$ST2/Models/LibriTTS/$f" "$BASE_URL/$f" || die "BASE_DL_FAIL $f"
done
SZ=$(stat -c %s "$ST2/Models/LibriTTS/epochs_2nd_00020.pth" 2>/dev/null || echo 0)
[ "$SZ" -gt 700000000 ] || die "BASE_CKPT_TRUNCATED ($SZ bytes)"
NP=$(find "$ST2/Utils" -name "*.pth" -o -name "*.t7" | wc -l)
[ "$NP" -ge 2 ] || die UTILS_MISSING
say "upstream StyleTTS2 @ $(cd "$ST2" && git rev-parse --short HEAD); base ckpt $SZ bytes (rev ${BASE_REV:0:8})"

# ---- 3. corpus ---------------------------------------------------------------
CORPUS_ARGS=(--out "$WK" --prefix "$VOICE" --min-minutes "${MIN_MINUTES:-60}" --min-rows "${MIN_ROWS:-500}")
case "$MODE" in
  --raw)      $VPY "$REPO/training/official_corpus.py" raw --src "${2:?--raw <dir>}" "${CORPUS_ARGS[@]}" 2>&1 | tee -a "$L" ;;
  --hifitts)  $VPY "$REPO/training/official_corpus.py" hifitts --root "${2:?--hifitts <root> <reader>}" \
                --reader "${3:?--hifitts <root> <reader>}" --minutes "${HIFI_MINUTES:-150}" "${CORPUS_ARGS[@]}" 2>&1 | tee -a "$L" ;;
  --jsonl)    $VPY "$REPO/training/official_corpus.py" jsonl --corpus "${2:?--jsonl <dir>}" "${CORPUS_ARGS[@]}" 2>&1 | tee -a "$L" ;;
  --prepared) say "using the prepared corpus in $WK" ;;
  *) die "unknown mode $MODE" ;;
esac
[ "${PIPESTATUS[0]}" = "0" ] || die CORPUS_FAIL
[ -s "$WK/metadata.json" ] || die "NO_CORPUS ($WK/metadata.json)"
NROWS=$($VPY -c "import json;print(len(json.load(open('$WK/metadata.json'))))")
say "corpus ready: $NROWS clips"
RONLY=${RENDER_ONLY_CKPT:-}
if [ -n "$RONLY" ]; then
  [ -s "$RONLY" ] || die "RENDER_ONLY_CKPT not found: $RONLY"
  [ -s "$TR/config.yml" ] || die "RENDER_ONLY_CKPT needs the voice's training config.yml at $TR/config.yml"
  say "=== RENDER ONLY: $(basename "$RONLY"), steps 4-10 skipped ==="
fi

# ---- 4-7. prep, config, instrument, stage-1 skip -----------------------------
if [ -z "$RONLY" ]; then
export ST2_DIR=$ST2 KOMODO_TRAIN_DIR=$TR ESPEAK_LANG
mkdir -p "$TR"
OUT=$(cd "$ST2" && PYTHONPATH=$ST2 $VPY "$REPO/configs/styletts2_libritts/prep_espeak.py" \
   --metadata-json "$WK/metadata.json" --clips "$WK/originals" --out "$TR" --min-rows "${PREP_MIN_ROWS:-400}" 2>&1 | tail -1)
say "$OUT"; [[ "$OUT" == PREP_OK* ]] || die PREP_FAIL
OUT=$(env EPOCHS_1ST=8 EPOCHS_2ND="${EPOCHS_2ND:-20}" MAXLEN="${MAXLEN:-260}" LAMBDA_F0="${LAMBDA_F0:-2.5}" \
    SLM_MINLEN="${SLM_MINLEN:-120}" SLM_MAXLEN="${SLM_MAXLEN:-160}" SLM_BP="${SLM_BP:-1.0}" SLM_SCALE="${SLM_SCALE:-0.03}" \
    $VPY "$REPO/configs/styletts2_libritts/make_config.py" 2>&1)
say "$OUT"; [[ "$OUT" == *CFG_OK* ]] || die CFGGEN_FAIL
if grep -q SLMADV_FIRED "$ST2/Modules/slmadv.py"; then say "critic already instrumented"
else $VPY "$REPO/patches/instrument_slm_critic.py" "$ST2" 2>&1 | tail -1 | tee -a "$L"
     grep -q SLMADV_FIRED "$ST2/Modules/slmadv.py" || die INSTRUMENT_FAIL; fi
# Optional melody judge (Bible §16 amendment: ON at lambda 0.05 for clean-class voices). Recovered patch, armed by
# env (PDISC/PDISC_LAMBDA/PDISC_START reach train_second.py); the run log must show PDISC_STATE armed=True.
if [ "${MELODY_JUDGE:-0}" = "1" ]; then
  $VPY "$REPO/patches/pdisc_melody_judge.py" "$ST2" 2>&1 | tail -1 | tee -a "$L"
  grep -q KOMODO_PDISC_V1 "$ST2/train_second.py" || die PDISC_PATCH_FAIL
  export PDISC=1 PDISC_LAMBDA="${PDISC_LAMBDA:-0.05}" PDISC_START="${PDISC_START:-1}"
  say "melody judge ON: lambda $PDISC_LAMBDA from epoch $PDISC_START"
fi
LOGDIR=$TR/logs; mkdir -p "$LOGDIR"
cp "$ST2/Models/LibriTTS/epochs_2nd_00020.pth" "$LOGDIR/first_stage.pth" || die FIRST_STAGE_COPY_FAIL
JOINT=$($VPY -c "import yaml;print(yaml.safe_load(open('$TR/config.yml'))['loss_params']['joint_epoch'])")
fi

render(){  # render <ckpt> <metadata.json> <script> <outdir> [ENV=V ...]
  local ck=$1 md=$2 sc=$3 od=$4; shift 4
  mkdir -p "$od"
  ( cd "$ST2" && env "$@" ST2DIR="$ST2" CKPT="$ck" CFG="$TR/config.yml" OUT="$od" SESSION_TXT="$sc" \
      METADATA="$md" CLIPS_DIR="$WK/originals" REF_PREFIX="${VOICE}_" JITTER=0 ESPEAK_LANG="$ESPEAK_LANG" \
      STYLEMODE=matched timeout 1800 $VPY "$REPO/render/komodo_session.py" )
}
pick_ckpt(){  # newest checkpoint, unless a crash mid-save truncated it
  local N1 N2; N1=$(ls -t "$LOGDIR"/epoch_2nd_*.pth 2>/dev/null | head -1)
  N2=$(ls -t "$LOGDIR"/epoch_2nd_*.pth 2>/dev/null | sed -n 2p)
  [ -n "$N1" ] || return 1
  if [ -n "$N2" ] && [ "$(stat -c %s "$N1")" -lt $(( $(stat -c %s "$N2") * 9 / 10 )) ]; then echo "$N2"; else echo "$N1"; fi; }

# ---- 8. render-early watcher ---------------------------------------------------
if [ -z "$RONLY" ]; then
: > "$S2LOG"; : > "$WATCHLOG"
( while true; do
    for CK in $(ls "$LOGDIR"/epoch_2nd_*.pth 2>/dev/null | sort); do
      N=$(basename "$CK" .pth); O=$REND/probe_$N
      [ -d "$O" ] && continue
      S1=$(stat -c %s "$CK"); sleep 30; [ "$S1" = "$(stat -c %s "$CK")" ] || continue   # still being written
      render "$CK" "$WK/metadata.json" "$REPO/render/texts/probe_en.txt" "$O" >> "$WATCHLOG" 2>&1
      echo "[watch] $N -> $(ls "$O" 2>/dev/null | tr '\n' ' ')" >> "$WATCHLOG"
      ship "$O/session.wav"; ship "$CK"
    done
    sleep 120
  done ) &
WATCH_PID=$!

# ---- 9. critic guard (schedule-aware) -----------------------------------------
( JSTART=""
  while sleep 60; do
    grep -aq SLMADV_FIRED "$S2LOG" && exit 0
    # joint training (and with it the critic) starts after epoch JOINT-1 is saved
    if [ -z "$JSTART" ] && ls "$LOGDIR"/epoch_2nd_"$(printf %05d $((JOINT - 1)))".pth >/dev/null 2>&1; then JSTART=$(date +%s); fi
    if [ -n "$JSTART" ] && [ $(( ($(date +%s) - JSTART) / 60 )) -ge "$GUARD_MIN" ]; then
      echo "[guard] critic silent ${GUARD_MIN} min into joint training - aborting" | tee -a "$L"
      pkill -f "train_secon[d].py"; exit 0
    fi
  done ) &
GUARD_PID=$!

# ---- train (stage 2 only) ------------------------------------------------------
say "=== TRAIN: train_second.py only (base = official epochs_2nd_00020) ==="
(cd "$ST2" && PYTHONPATH=$ST2 timeout "${TRAIN_TIMEOUT_H:-24}h" $VPY train_second.py --config_path "$TR/config.yml") > "$S2LOG" 2>&1
RC=$?
kill "$GUARD_PID" 2>/dev/null
sleep 5; kill "$WATCH_PID" 2>/dev/null; wait "$WATCH_PID" 2>/dev/null
pkill -f "render/komodo_session.py" 2>/dev/null   # a probe still running must not overlap the final renders
FIRES=$(grep -ac SLMADV_FIRED "$S2LOG")
say "s2 rc=$RC fire_lines=$FIRES (one line per 25 critic steps) ckpts=$(ls "$LOGDIR"/epoch_2nd_*.pth 2>/dev/null | wc -l)"
ship "$S2LOG"
[ "$FIRES" -ge 1 ] || die "CRITIC_DEAD: the SLM critic never fired (docs/FINDINGS.md §1)"
[ "$FIRES" -ge 1000 ] || say "CRITIC_LOW_FIRES=$FIRES (under 1,000 lines: a weak dose; check SLM_* and the clip lengths)"
CKPT=$(pick_ckpt) || die S2_NO_CKPT
ship "$CKPT"; ship "$TR/config.yml"
if [ "$RC" = "124" ]; then
  # TRAIN_TIMEOUT_H is a budget, not a failure: render from the newest complete checkpoint.
  say "TRAIN_TIMEOUT_H reached: training stopped on budget; rendering $(basename "$CKPT")"
elif [ "$RC" != "0" ]; then
  tail -15 "$S2LOG" | tee -a "$L"
  die "TRAIN_CRASHED rc=$RC: checkpoint $(basename "$CKPT") and logs shipped, final renders skipped"
fi
else
  CKPT=$RONLY
fi

# ---- 11-12. REFCAP + final renders + burst report -------------------------------
REFS=$WK/metadata_refs.json
$VPY - "$WK/metadata.json" "$REFS" "$REFCAP" <<'PYR' 2>&1 | tail -1 | tee -a "$L"
import json, sys
rows = json.load(open(sys.argv[1])); cap = int(sys.argv[3])
keep = rows[:cap] if 0 < cap < len(rows) else rows
json.dump(keep, open(sys.argv[2], "w"))
print(f"REFCAP {'OK %d of %d' % (cap, len(rows)) if len(keep) < len(rows) else 'SKIPPED n=%d' % len(rows)}")
PYR
say "=== FINAL RENDERS with $(basename "$CKPT") ==="
read -r -a REXTRA <<< "${RENDER_ENV:-}"
NWANT=0; NGOT=0
for SC in ${RENDER_TEXTS:-$REPO/render/texts/long_form_en.txt}; do
  NWANT=$((NWANT + 1)); RN=$(basename "$SC" .txt)
  [ -s "$SC" ] || { say "RENDER_SCRIPT_MISSING $SC"; continue; }
  render "$CKPT" "$REFS" "$SC" "$REND/$RN" "${REXTRA[@]}" 2>&1 | tail -3 | tee -a "$L"
  if [ -s "$REND/$RN/session.wav" ]; then NGOT=$((NGOT + 1)); ship "$REND/$RN/session.wav"; else say "RENDER_EMPTY $RN"; fi
done
say "renders: $NGOT of $NWANT"
say "--- burst report (protect the listener: frame RMS > 0.5 for >= 100 ms) ---"
$VPY "$REPO/gates/burst_gate.py" "$REND"/*/session.wav 2>&1 | tee -a "$L"
say "next: transcribe each render and diff it against its script (gates/asr_gate.py), then listen blind (tools/blind_pack.py)"
[ "$NGOT" -ge "$NWANT" ] || die TOO_FEW_RENDERS
for f in "$L" "$WATCHLOG"; do ship "$f"; done
say "=== DONE: $CKPT ==="
