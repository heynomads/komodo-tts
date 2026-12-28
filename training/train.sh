#!/bin/bash
# KOKORO TRACK (default track: training/train_official.sh).
# Full Komodo training run: stage 1 (identity) then stage 2 (prosody, style
# diffusion, SLM joint), with a follower that renders a probe from EVERY
# stage-2 checkpoint as it lands.
#
# Why every epoch: quality is non-monotonic (several voices peaked at stage-2
# epoch 2 and degraded after); the per-epoch probes let the ear pick the peak.
# Why render at once: a model that cannot speak at epoch 1 will not speak at
# epoch 10 — mel loss is not evidence of a renderable voice.
#
# Usage:
#   KOMODO_WORK=/root KOMODO_TRAIN_DIR=/data/myvoice bash training/train.sh
# Optional:
#   KOMODO_SHIP_CMD  command run on every checkpoint/probe/log, with the file
#                    path appended, e.g. 'rclone copy --checksum' plus a remote,
#                    or 'aws s3 cp' plus your own bucket URL. The follower
#                    only prunes a local checkpoint after the ship command
#                    returned 0 for it. Unset = keep everything locally.
#   KEEP_LOCAL       stage-2 checkpoints to keep on disk (default 2)
#   KOMODO_LANG      en (default) or de — language of the per-epoch probe
#   KOMODO_BASE_CONFIG / TRAIN_LIST / EPOCHS_1ST / EPOCHS_2ND / LAMBDA_F0 / SLM_* — passed to
#                    configs/make_config.py (see its docstring)
set -uo pipefail
WORK=${KOMODO_WORK:-$HOME}
T=${KOMODO_TRAIN_DIR:?set KOMODO_TRAIN_DIR}
REPO=$(cd "$(dirname "$0")/.." && pwd)
KEEP=${KEEP_LOCAL:-2}
SHIP=${KOMODO_SHIP_CMD:-}
LOG=$WORK/train.log
exec > >(tee -a "$LOG") 2>&1
echo "[RUN] start $(date -u)"
# shellcheck disable=SC1091
. "$WORK/venv/bin/activate"
python "$REPO/configs/make_config.py" --out "$T/config.yml" || exit 1
CFG=$T/config.yml
LOGDIR=$(python -c "import yaml;print(yaml.safe_load(open('$CFG'))['log_dir'])")
cd "$WORK/kikiri/StyleTTS2"

ship() {  # ship <file>; returns 0 if shipped or if no ship command is set
  [ -z "$SHIP" ] && return 0
  # shellcheck disable=SC2086
  $SHIP "$1"
}

render_probe() {  # render_probe <ckpt> <voicepack> <out.wav>
  if [ "${KOMODO_LANG:-en}" = "de" ]; then
    python "$REPO/german/render_german.py" "$1" "$2" "$3"
  else
    python "$REPO/render/render_voicepack.py" "$1" "$2" "$3" --text-file "$REPO/render/texts/long_form_en.txt"
  fi
}

follower() {
  seen=""
  while true; do
    for ck in $(ls "$LOGDIR"/epoch_2nd_*.pth 2>/dev/null | sort); do
      base=$(basename "$ck" .pth); idx=${base##*_}
      case " $seen " in *" $idx "*) continue;; esac
      sleep 20                                   # let the writer finish
      probe=$WORK/probe_$idx.wav
      vp=$WORK/probe_$idx.vp.pt
      python "$WORK/kikiri/scripts/extract_voicepack.py" --model "$ck" \
        --style-encoder-model "$LOGDIR/first_stage.pth" --audio-dir "$T/wavs" \
        --output "$vp" --num-samples 60 --device cpu > /dev/null \
        && render_probe "$ck" "$vp" "$probe" \
        && python "$REPO/gates/numeric_gate.py" "$probe" \
        && echo "[FOLLOWER] probe $idx OK -> $probe"
      if ship "$ck"; then
        ship "$probe" || true
        seen="$seen $idx"
        # prune only what has been shipped (or everything but the newest KEEP
        # when nothing is shipped off-box — then nothing is ever deleted)
        if [ -n "$SHIP" ]; then
          ls -t "$LOGDIR"/epoch_2nd_*.pth | tail -n +$((KEEP + 1)) | xargs -r rm -f
        fi
      else
        echo "[FOLLOWER] ship FAILED for $ck — keeping it, will retry"
      fi
      df -h / | tail -1
    done
    [ -f "$WORK/TRAIN_EXITED" ] && break
    sleep 60
  done
  echo "[FOLLOWER] done"
}

rm -f "$WORK/TRAIN_EXITED" "$WORK/DONE" "$WORK/FAIL"
if [ -f "$LOGDIR/first_stage.pth" ]; then
  echo "[RUN] stage 1 already complete, skipping"
else
  timeout 6h python train_first.py --config_path "$CFG"; S1=$?
  if [ $S1 -ne 0 ] || [ ! -f "$LOGDIR/first_stage.pth" ]; then
    echo "FAIL stage1 exit=$S1" | tee "$WORK/FAIL"; ship "$LOG"; exit 1
  fi
  # stage-1 epoch checkpoints are only needed to produce first_stage.pth
  ls "$LOGDIR"/epoch_1st_*.pth 2>/dev/null | head -n -1 | xargs -r rm -f
fi
ship "$LOGDIR/first_stage.pth" && echo "[RUN] first_stage shipped"
follower & FPID=$!
timeout 24h python train_second.py --config_path "$CFG"; S2=$?
touch "$WORK/TRAIN_EXITED"
wait $FPID
ship "$LOG" || true
if [ $S2 -ne 0 ]; then echo "FAIL stage2 exit=$S2" | tee "$WORK/FAIL"; exit 1; fi
echo "RUN_DONE $(date -u)" | tee "$WORK/DONE"
