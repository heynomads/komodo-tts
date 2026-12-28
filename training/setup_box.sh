#!/bin/bash
# KOKORO TRACK (default track: training/train_official.sh).
# Set up a fresh rented GPU box (Ubuntu, CUDA 12.x) for Komodo training.
#
# What it does:
#   1. system packages (espeak-ng is installed from apt, never bundled — GPLv3)
#   2. clones kikiri-tts (Kokoro-82M training recipe) at the pinned commit
#   3. builds a CLEAN venv with a matched torch+torchaudio pair
#   4. G0 gate: imports every package the trainer and renderers need
#
# Usage:  KOMODO_WORK=/root bash training/setup_box.sh
#   KOMODO_WORK   where kikiri, the venv and logs go (default: $HOME)
#   KIKIRI_REF    kikiri-tts commit to check out (default: the one we used)
#
# Never trust a script-printed DONE on its own: after this finishes, also run
# training/pilot.sh — it proves the trainer actually trains.
set -euo pipefail
WORK=${KOMODO_WORK:-$HOME}
KIKIRI_REF=${KIKIRI_REF:-a12d0410e89841e6f3c09958ae5c072f90ae1d49}
LOG=$WORK/setup.log
mkdir -p "$WORK"
exec > >(tee -a "$LOG") 2>&1
echo "[SETUP] start $(date -u)"
df -h / "$WORK" | tail -2

SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo -n"   # rented boxes log in as root (RunPod) or as ubuntu (Lambda, AWS)
if command -v apt-get >/dev/null; then
  $SUDO apt-get update -qq && $SUDO apt-get install -y -qq espeak-ng ffmpeg tmux git jq python3-venv > /dev/null
fi

if [ ! -d "$WORK/kikiri/.git" ]; then
  git clone --recursive -q https://github.com/semidark/kikiri-tts "$WORK/kikiri"
fi
( cd "$WORK/kikiri" && git fetch -q origin && git checkout -q "$KIKIRI_REF" && git submodule update --init --recursive -q )
echo "[SETUP] kikiri-tts at $(cd "$WORK/kikiri" && git rev-parse HEAD)"

# CLEAN venv (no --system-site-packages): mixing a box image's torch with pip
# packages segfaulted intermittently inside torch.stft. torch + torchaudio MUST
# be installed together by pip as a matched pair.
python3 -m venv "$WORK/venv"
# shellcheck disable=SC1091
. "$WORK/venv/bin/activate"
pip install -q --upgrade pip
# PINNED: 2.6.0+cu124 was the stable generation for us; newer builds segfaulted
# at random on an A40 host, and 2.5.x is blocked by transformers' torch>=2.6 floor.
pip install -q torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
# every later install keeps that torch pair (a dependency asking for "torch" must not upgrade it)
printf 'torch==2.6.0\ntorchaudio==2.6.0\n' > "$WORK/torch-constraint.txt"
export PIP_CONSTRAINT="${PIP_CONSTRAINT:-$WORK/torch-constraint.txt}"
pip install -q kokoro "misaki[en]" accelerate soundfile librosa munch pydub pyyaml einops einops-exts \
  pandas nltk encodec matplotlib scipy tensorboard tqdm cython numpy "setuptools<75" wheel transformers
# kikiri-tts at the pinned commit keeps its trainer's requirements in the StyleTTS2 submodule (no top-level
# requirements.txt). Skip the "typing" backport it lists: on Python 3 it can shadow the standard library.
REQ="$WORK/kikiri/requirements.txt"; [ -f "$REQ" ] || REQ="$WORK/kikiri/StyleTTS2/requirements.txt"
grep -vE '^\s*typing\s*$' "$REQ" > "$WORK/kikiri-requirements.txt"
pip install -q -r "$WORK/kikiri-requirements.txt"
# misaki needs phonemizer-fork, NOT phonemizer (they shadow each other)
pip uninstall -y -q phonemizer phonemizer-fork || true
pip install -q phonemizer-fork espeakng-loader
pip install -q git+https://github.com/resemble-ai/monotonic_align.git
echo "[SETUP] venv ok"

# G0: every import the trainer, the prep and the renderers need, in one shot.
python - <<'PYEOF'
import torch
from kokoro import KModel, KPipeline
from misaki import en
from monotonic_align import maximum_path
import encodec, matplotlib, librosa, soundfile, yaml, pandas, tensorboard, einops_exts
print("[SETUP] imports ok; cuda:", torch.cuda.is_available())
PYEOF
( cd "$WORK/kikiri/StyleTTS2" && python -c "import train_first, train_second" ) \
  && echo "[SETUP] trainer imports ok"
df -h / "$WORK" | tail -2
echo "[SETUP] SETUP_DONE $(date -u)"
