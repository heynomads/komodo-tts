#!/bin/bash
# Komodo demo voice on a rented Lambda A100: runs the PUBLISHED repo runner (training/train_official.sh) unchanged.
set -uo pipefail
K=$HOME/kit; LOG=$HOME/box.log
say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
say "box start: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
sudo apt-get update -qq >/dev/null 2>&1; sudo apt-get install -y -qq espeak-ng ffmpeg python3-venv git >/dev/null 2>&1
python3 -m venv "$HOME/fetchenv" && "$HOME/fetchenv/bin/pip" install -q huggingface_hub hf_transfer pyarrow >> "$HOME/fetch.log" 2>&1
mkdir -p "$HOME/hifi/hi_fi_tts_v0" && cp "$K"/manifests/* "$HOME/hifi/hi_fi_tts_v0/"
HF_HUB_ENABLE_HF_TRANSFER=1 "$HOME/fetchenv/bin/python" "$K/fetch_6097.py" "$HOME/hifi/hi_fi_tts_v0" >> "$HOME/fetch.log" 2>&1 \
  || { say "FETCH_FAIL"; tail -5 "$HOME/fetch.log" | tee -a "$LOG"; touch "$HOME/BOX_FAIL"; exit 1; }
say "$(grep FETCH_SUMMARY "$HOME/fetch.log")"; rm -rf "$HOME/hfdl"
D=$K/demo_texts
cd "$K/komodo-tts" && KOMODO_WORK=$HOME/kw VOICE=komodo HIFI_MINUTES=150 TRAIN_TIMEOUT_H=${TRAIN_H:-5.6} \
  RENDER_TEXTS="$D/story.txt $D/explainer.txt $D/assistant.txt $D/energetic.txt $D/question.txt $D/long.txt" \
  RENDER_ENV="GAP_SENT_S=0.45 GAP_OPEN_S=0.3 GAP_CUE_S=1.2" \
  bash training/train_official.sh --hifitts "$HOME/hifi/hi_fi_tts_v0" 6097 >> "$LOG" 2>&1
RC=$?
CK=$(ls -t "$HOME"/kw/tr/logs/epoch_2nd_*.pth 2>/dev/null | head -1)
if [ -n "$CK" ] && [ -s "$HOME/kw/work/metadata_refs.json" ]; then   # calm piece with the default meditation pacing
  ( cd "$HOME/kw/st2" && env ST2DIR="$HOME/kw/st2" CKPT="$CK" CFG="$HOME/kw/tr/config.yml" OUT="$HOME/kw/rend/calm" \
     SESSION_TXT="$D/calm.txt" METADATA="$HOME/kw/work/metadata_refs.json" CLIPS_DIR="$HOME/kw/work/originals" \
     REF_PREFIX=komodo_ JITTER=0 ESPEAK_LANG=en-us STYLEMODE=matched \
     "$HOME/kw/venv_official/bin/python" "$K/komodo-tts/render/komodo_session.py" ) >> "$LOG" 2>&1
fi
say "BOX_DONE rc=$RC ckpt=$(basename "${CK:-none}")"; touch "$HOME/BOX_DONE"
