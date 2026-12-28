#!/bin/bash
# KOKORO TRACK (default track: training/train_official.sh).
# PILOT BEFORE COMMIT: a ~10-minute miniature of the full melody recipe.
#
# Trains one epoch of each stage on 40 clips with diffusion AND joint training
# switched on from epoch 0, then proves every effect for real:
#   - both stages exit 0 and write checkpoints
#   - the style (Sty) and diffusion (Diff) losses are ALIVE (non-zero) —
#     "enabling" diffusion with lambda 0 silently trains nothing
#   - a probe render is speech, not a drone
# Only a PILOT_PASS clears the full run (training/train.sh).
#
# Usage:  KOMODO_WORK=/root KOMODO_TRAIN_DIR=/data/myvoice bash training/pilot.sh
set -uo pipefail
WORK=${KOMODO_WORK:-$HOME}
T=${KOMODO_TRAIN_DIR:?set KOMODO_TRAIN_DIR}
REPO=$(cd "$(dirname "$0")/.." && pwd)
P=$T/pilot
LOG=$WORK/pilot.log
exec > >(tee -a "$LOG") 2>&1
echo "[PILOT] start $(date -u)"
# shellcheck disable=SC1091
. "$WORK/venv/bin/activate"

# 1. miniature data: 40 train lines, 4 val lines, shared wavs/OOD/base weights
mkdir -p "$P"
head -n 40 "$T/train_list.txt" > "$P/train_list.txt"
head -n 4 "$T/val_list.txt" > "$P/val_list.txt"
ln -sfn "$T/wavs" "$P/wavs"
ln -sf "$T/OOD_texts.txt" "$P/OOD_texts.txt"
ln -sf "$T/kokoro_base.pth" "$P/kokoro_base.pth"
KOMODO_TRAIN_DIR=$P python "$REPO/configs/make_config.py" --pilot --out "$P/config_pilot.yml" || exit 1

# 2. train both stages, logging VRAM so you can size the real batch
cd "$WORK/kikiri/StyleTTS2"
rm -rf logs/pilot
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> "$WORK/pilot_vram.log"; sleep 15; done ) &
VRAMPID=$!
timeout 40m python train_first.py --config_path "$P/config_pilot.yml"; S1=$?
timeout 40m python train_second.py --config_path "$P/config_pilot.yml"; S2=$?
kill $VRAMPID 2>/dev/null
echo "[PILOT] exit codes s1=$S1 s2=$S2"
echo "[PILOT] peak VRAM: $(sort -n "$WORK/pilot_vram.log" | tail -1)"
CK=$(ls -t logs/pilot/epoch_2nd_*.pth 2>/dev/null | head -1)
FS=logs/pilot/first_stage.pth
if [ -z "$CK" ] || [ ! -f "$FS" ]; then echo "PILOT_FAIL no-checkpoint"; exit 1; fi

# 3. loss liveness: Sty and Diff must be non-zero in the stage-2 output
python - "$LOG" <<'PYEOF'
import re, sys
txt = open(sys.argv[1], errors="ignore").read()
sty = [float(x) for x in re.findall(r"[Ss]ty[a-zA-Z_ ]*[:=] *([0-9.]+)", txt)]
dif = [float(x) for x in re.findall(r"[Dd]iff?[a-zA-Z_ ]*[:=] *([0-9.]+)", txt)]
assert sty and max(sty) > 0.001, f"Sty loss dead: {sty[-5:]}"
assert dif and max(dif) > 0.001, f"Diff loss dead: {dif[-5:]}"
print("[PILOT] Sty/Diff ALIVE", sty[-2:], dif[-2:])
PYEOF
[ $? -ne 0 ] && echo "PILOT_FAIL dead-losses" && exit 1

# 4. probe render (voicepack path) + objective speech check
VP=$WORK/pilot_probe.vp.pt
python "$WORK/kikiri/scripts/extract_voicepack.py" --model "$CK" --style-encoder-model "$FS" \
  --audio-dir "$T/wavs" --output "$VP" --num-samples 40 --device cpu > /dev/null || { echo "PILOT_FAIL voicepack"; exit 1; }
PT=$WORK/pilot_probe.txt
if [ "${KOMODO_LANG:-en}" = "de" ]; then   # German: espeak-de phonemes through KModel (german/render_german.py)
  echo "Der Zug fuhr langsam aus dem Bahnhof, und draußen zog die Stadt in der Abendsonne vorbei." > "$PT"
  python "$REPO/german/render_german.py" "$CK" "$VP" "$WORK/pilot_probe.wav" --text-file "$PT" || { echo "PILOT_FAIL probe"; exit 1; }
else
  cp "$REPO/render/texts/long_form_en.txt" "$PT"
  python "$REPO/render/render_voicepack.py" "$CK" "$VP" "$WORK/pilot_probe.wav" \
    --text-file "$PT" || { echo "PILOT_FAIL probe"; exit 1; }
fi
NG=$(python "$REPO/gates/numeric_gate.py" "$WORK/pilot_probe.wav"); NGX=$?; echo "$NG"
if [ $NGX -ne 0 ]; then
  # The harmonic floor of numeric_gate.py was calibrated on English narration. On 6 Dec 2026 it failed real studio
  # recordings of Thorsten-Voice (his own clips 1.8-1.9x) and a German pilot probe that Whisper heard word for word
  # (16/16) - a false PILOT_FAIL. So: when the probe fails ONLY the harmonic check AND the floor fails this speaker's
  # own training clips too, the floor cannot judge this voice and a Whisper word check decides (KOMODO_ASR_PY = a
  # python with faster-whisper, KOMODO_ASR_MODEL = small by default). Any other numeric failure still fails.
  echo "$NG" | grep -Eq 'FAIL no harmonic structure \([0-9.]+x\)$' || { echo "PILOT_FAIL probe-is-not-speech"; exit 1; }
  # shellcheck disable=SC2046
  if python "$REPO/gates/numeric_gate.py" $(ls "$T/wavs/"*.wav | head -3); then
    echo "PILOT_FAIL probe-is-not-speech (the harmonic floor passes this speaker's real clips)"; exit 1
  fi
  [ -n "${KOMODO_ASR_PY:-}" ] || { echo "PILOT_FAIL probe-is-not-speech (the harmonic floor fails this speaker's real clips too; set KOMODO_ASR_PY for a word check)"; exit 1; }
  "$KOMODO_ASR_PY" "$REPO/gates/asr_gate.py" --language "${KOMODO_LANG:-en}" --model "${KOMODO_ASR_MODEL:-small}" \
    "@$PT" "$WORK/pilot_probe.wav" || { echo "PILOT_FAIL probe-words (Whisper word check)"; exit 1; }
  echo "[PILOT] the harmonic floor cannot judge this speaker (fails its real clips too); the Whisper word check passed"
fi
echo "PILOT_PASS $(date -u)  probe: $WORK/pilot_probe.wav (listen to it)"
