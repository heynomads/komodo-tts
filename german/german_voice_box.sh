#!/bin/bash
# German Komodo voice on one GPU box (6 Dec 2026): Thorsten-Voice (CC0) on top of the Komodo German base (HUI, CC0).
# Kokoro track, documented clone path (docs/GERMAN.md, docs/CLONE_A_VOICE.md appendix A):
#   stage 1 WARM-STARTED from the German base first_stage.pth (identity is shaped in stage 1 on this track),
#   then stage 2 with the full melody recipe (configs/komodo_melody.yml: style diffusion from epoch 2, joint from 4).
# Gates, in order (a failure stops the run with DE_FAIL <step>):
#   G0 setup_box.sh imports | G1 data prepared (german/prep_thorsten.py, >= 60 min at >= 46 dB) | G2 the base loads into
#   the pinned kikiri model with >= 95 % of every module's tensors (no phantom load) | G3 pilot.sh PILOT_PASS (both
#   stages save, Sty/Diff alive, a German probe is speech) | G4 train.sh (stage 1 + stage 2, a German probe per epoch).
# usage: DE_WORK=/home/ubuntu/de_run DE_BASE=<first_stage.pth of the German base> [DE_DATA=<prepared dir>]
#        [EPOCHS_1ST=10 EPOCHS_2ND=8 DE_MINUTES=120] [DE_STOP_AFTER=G2: CPU-only prep + checks] bash german/german_voice_box.sh
# Output: $DE_WORK/DE_DONE or $DE_WORK/DE_FAIL, log $DE_WORK/de_box.log, checkpoints in kikiri/StyleTTS2/<log_dir>.
set -uo pipefail
W=${DE_WORK:?set DE_WORK}; BASE=${DE_BASE:?set DE_BASE}
REPO=$(cd "$(dirname "$0")/.." && pwd)
T=${DE_DATA:-$W/de_thorsten}; LOG=$W/de_box.log
mkdir -p "$W"; rm -f "$W/DE_DONE" "$W/DE_FAIL"
say(){ echo "[$(date -u +%F' '%T)] $*" | tee -a "$LOG"; }
fail(){ say "DE_FAIL $1"; echo "$1" > "$W/DE_FAIL"; exit 1; }
say "German voice box start: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null) | repo $REPO"

# G0: environment (kikiri-tts pinned, torch 2.6 cu124, import gate)
if ! grep -q SETUP_DONE "$W/setup.log" 2>/dev/null; then
  KOMODO_WORK=$W bash "$REPO/training/setup_box.sh" > "$W/setup.out" 2>&1 || fail "G0 setup (see $W/setup.log)"
fi
grep -q "trainer imports ok" "$W/setup.log" || fail "G0 trainer imports"
# shellcheck disable=SC1091
. "$W/venv/bin/activate"
grep -q SLMADV_FIRED "$W/kikiri/StyleTTS2/Modules/slmadv.py" 2>/dev/null \
  || python "$REPO/patches/instrument_slm_critic.py" "$W/kikiri/StyleTTS2" >> "$LOG" 2>&1 || fail "G0 critic patch"
say "G0 ok: kikiri $(cd "$W/kikiri" && git rev-parse --short HEAD), torch $(python -c 'import torch;print(torch.__version__)')"

# G1: data
if [ ! -s "$T/train_list.txt" ]; then
  pip install -q pyarrow soxr huggingface_hub >> "$LOG" 2>&1
  python "$REPO/german/prep_thorsten.py" --out "$T" --kikiri "$W/kikiri" --minutes "${DE_MINUTES:-120}" > "$W/prep.log" 2>&1 \
    || fail "G1 prep (see $W/prep.log)"
fi
ln -sf "$(readlink -f "$BASE")" "$T/kokoro_base.pth"
say "G1 ok: $(grep -c . "$T/train_list.txt") train / $(grep -c . "$T/val_list.txt") val lines, $(grep -c . "$T/OOD_texts.txt") OOD; base $(readlink -f "$T/kokoro_base.pth")"

# G2: the German base must really load into this code (a silent strict=False miss once left 256 decoder tensors random)
KOMODO_TRAIN_DIR=$T python "$REPO/configs/make_config.py" --out "$T/config_check.yml" >> "$LOG" 2>&1 || fail "G2 config"
( cd "$W/kikiri/StyleTTS2" && python - "$T/config_check.yml" "$T/kokoro_base.pth" <<'PYEOF'
import sys, yaml, torch
_tl = torch.load; torch.load = lambda *x, **k: _tl(*x, **{**k, "weights_only": False})   # torch 2.6 default (the trainers do the same)
cfg = yaml.safe_load(open(sys.argv[1]))
from models import build_model, load_ASR_models, load_F0_models
from utils import recursive_munch
from Utils.PLBERT.util import load_plbert
m = build_model(recursive_munch(cfg["model_params"]), load_ASR_models(cfg["ASR_path"], cfg["ASR_config"]),
                load_F0_models(cfg["F0_path"]), load_plbert(cfg["PLBERT_dir"]))
net = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["net"]
bad = []
for k in ["text_encoder", "decoder", "style_encoder", "predictor", "bert", "bert_encoder", "text_aligner", "pitch_extractor"]:
    if k not in net or k not in m: continue
    own = m[k].state_dict(); sd = {kk.replace("module.", ""): v for kk, v in net[k].items()}
    hit = sum(1 for kk, v in sd.items() if kk in own and own[kk].shape == v.shape)
    print(f"[G2] {k}: {hit}/{len(own)} tensors match", flush=True)
    if hit < 0.95 * len(own): bad.append(k)
if bad: sys.exit(f"G2 PHANTOM LOAD: {bad}")
print("[G2] base loads", flush=True)
PYEOF
) >> "$LOG" 2>&1 || fail "G2 base does not load into kikiri (see $LOG)"
say "G2 ok: $(grep -c 'tensors match' "$LOG") modules checked"
[ "${DE_STOP_AFTER:-}" = G2 ] && { say "stopping after G2 as asked (DE_STOP_AFTER=G2): no GPU work done"; exit 0; }

# G3: pilot (10 minutes, German probe)
if ! grep -q PILOT_PASS "$W/pilot.log" 2>/dev/null; then
  KOMODO_WORK=$W KOMODO_TRAIN_DIR=$T KOMODO_LANG=de bash "$REPO/training/pilot.sh" > "$W/pilot.out" 2>&1
  grep -q PILOT_PASS "$W/pilot.log" || fail "G3 pilot ($(grep -o 'PILOT_FAIL.*' "$W/pilot.log" | tail -1))"
fi
say "G3 ok: $(grep PILOT_PASS "$W/pilot.log" | tail -1 | cut -c1-120)"

# G4: the run (stage 1 warm start + stage 2 melody recipe, a German probe per stage-2 epoch)
KOMODO_WORK=$W KOMODO_TRAIN_DIR=$T KOMODO_LANG=de EPOCHS_1ST=${EPOCHS_1ST:-10} EPOCHS_2ND=${EPOCHS_2ND:-8} \
  bash "$REPO/training/train.sh" > "$W/train.out" 2>&1
[ -f "$W/DONE" ] || fail "G4 train ($(cat "$W/FAIL" 2>/dev/null))"
say "G4 ok: $(cat "$W/DONE")"
touch "$W/DE_DONE"; say "DE_DONE"
