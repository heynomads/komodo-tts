#!/bin/bash
# KOKORO TRACK (default track: training/train_official.sh).
# PILOT-BEFORE-COMMIT harness for a stage-2 RESUME / warm start.
#
# training/pilot.sh covers a fresh clone. Use this one before you continue a
# stage-2 run from an existing checkpoint — the path where the "phantom load"
# lives (a loader that prints "loaded" while loading nothing; see
# docs/FINDINGS.md §2). It runs the EXACT config on a tiny slice, then checks:
#   1. the trainer did not crash
#   2. every module loaded >= 90% of its tensors (needs the strict loader from
#      patches/strict_checkpoint_loader.py, which prints "n/m tensors matched")
#   3. a checkpoint was saved and weights DRIFTED rather than being REPLACED
#   4. a render from it is speech, not a drone
# Exit 0 = cleared for the full run. ~10 minutes.
#
# Usage: smoke_train.sh <config.yml> <warm_ckpt|NONE> <first_stage.pth> <audio_dir> [n_files=40]
#   env: KOMODO_WORK (kikiri + venv location, default $HOME)
set -u
CFG=${1:?usage: smoke_train.sh <config.yml> <warm_ckpt|NONE> <first_stage.pth> <audio_dir> [n_files]}
WARM=${2:?pass the warm-start ckpt path, or NONE for cold runs}
FIRST=${3:?pass the stage-1 checkpoint (first_stage.pth)}
AUDIO=${4:?pass the training wav folder}
NF=${5:-40}
WORK=${KOMODO_WORK:-$HOME}
REPO=$(cd "$(dirname "$0")/.." && pwd)
SMOKE=$(mktemp -d "$WORK/smoke_XXXX")
fail() { echo "SMOKE FAIL: $1"; exit 1; }
# shellcheck disable=SC1091
. "$WORK/venv/bin/activate"

# 1. Miniature config: same recipe, tiny train list, 1 epoch, own log dir
python3 - "$CFG" "$SMOKE" "$NF" <<'PYEOF' || exit 1
import sys, yaml
cfg, work, nf = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = yaml.safe_load(open(cfg))
lines = [l for l in open(c["data_params"]["train_data"]) if l.strip()][:nf]
open(f"{work}/train_list.txt", "w").writelines(lines)
open(f"{work}/val_list.txt", "w").writelines(lines[:4])
c["data_params"]["train_data"] = f"{work}/train_list.txt"
c["data_params"]["val_data"] = f"{work}/val_list.txt"
c["log_dir"] = f"{work}/logs"
c["epochs_2nd"] = 1
c["save_freq"] = 1
c["batch_size"] = min(c.get("batch_size", 4), 2)
yaml.safe_dump(c, open(f"{work}/config_smoke.yml", "w"), sort_keys=False)
print("smoke config written")
PYEOF
mkdir -p "$SMOKE/logs"
FS=$(python3 -c "import yaml;print(yaml.safe_load(open('$CFG')).get('first_stage_path','first_stage.pth'))")
cp "$FIRST" "$SMOKE/logs/$FS"

# 2. Run the miniature (foreground, capped at 20 min)
cd "$WORK/kikiri/StyleTTS2" || fail "no kikiri checkout under $WORK"
timeout 1200 env TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python3 train_second.py \
  --config_path "$SMOKE/config_smoke.yml" > "$SMOKE/train.log" 2>&1
grep -q "Traceback" "$SMOKE/train.log" && { tail -5 "$SMOKE/train.log"; fail "trainer crashed"; }

# 3. The load was REAL: no module below 90% matched
if [ "$WARM" != "NONE" ]; then
  grep "tensors matched" "$SMOKE/train.log" || fail "no load-fidelity lines — apply patches/strict_checkpoint_loader.py"
  BAD=$(grep "tensors matched" "$SMOKE/train.log" | awk -F"[(/]" '{if ($2/$3 < 0.9) print}' | wc -l)
  [ "$BAD" -eq 0 ] || fail "a module loaded <90% of tensors"
fi

# 4. A checkpoint exists, and (warm case) weights DRIFTED, not REPLACED
CK=$(ls -t "$SMOKE"/logs/epoch_2nd_*.pth 2>/dev/null | head -1)
[ -n "$CK" ] || fail "no checkpoint saved"
if [ "$WARM" != "NONE" ]; then
  TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python3 - "$WARM" "$CK" <<'PYEOF' || exit 1
import sys, torch
def strip(sd): return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
old = torch.load(sys.argv[1], map_location="cpu")["net"]
new = torch.load(sys.argv[2], map_location="cpu")["net"]
for mod in ["predictor", "decoder", "style_encoder"]:
    o, n = strip(old[mod]), strip(new[mod])
    num = sum((n[k].float() - o[k].float()).norm().item() for k in o if k in n)
    den = sum(o[k].float().norm().item() for k in o)
    rel = num / max(den, 1e-9)
    print(f"smoke drift {mod}: {rel:.5f}")
    assert rel < 0.2, f"{mod} rel-change {rel:.3f} — weights REPLACED, phantom load!"
print("weight drift sane (warm start is real)")
PYEOF
fi

# 5. Render from the smoke checkpoint and speech-check it
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python3 "$WORK/kikiri/scripts/extract_voicepack.py" \
  --model "$CK" --style-encoder-model "$FIRST" --audio-dir "$AUDIO" \
  --output "$SMOKE/vp.pt" --num-samples 40 --device cpu > /dev/null 2>&1 || fail "voicepack extraction failed"
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python3 "$REPO/render/render_voicepack.py" "$CK" "$SMOKE/vp.pt" "$SMOKE/probe.wav" \
  > /dev/null 2>&1 || fail "render failed"
python3 "$REPO/gates/voice_gate.py" --speech-only "$SMOKE/probe.wav" || fail "render is a DRONE — do not launch full scale"
echo "SMOKE PASS — cleared for full-scale launch (artifacts in $SMOKE)"
