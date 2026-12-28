#!/bin/bash
# Optional "marriage": fine-tune the universal KokoroVocosHead on one cloned
# voice, then render a probe through it. ~4-5 h on one L40S/A100 at batch 16.
#
# Usage:
#   KOMODO_WORK=/root bash vocoder_head/marry.sh <stage2_ckpt> <first_stage.pth> \
#       <train_list.txt> <wavs_dir> <head_ckpt.pt> <out_dir> [end_step=65000]
# --steps is ABSOLUTE: from the universal checkpoint (step 50,000),
# end_step=65000 = 15k new steps, what our per-voice marriages used (they
# started from the 52.5k dialect-exposed head; pass end_step accordingly).
# Checkpoints every 2,500 steps: probe several and let a blind ear pick —
# the peak can be early.
set -uo pipefail
CK=${1:?stage-2 ckpt}; FS=${2:?first_stage.pth}; LIST=${3:?train_list.txt}
WAVS=${4:?wavs dir}; UNI=${5:?universal head ckpt}; OUT=${6:?out dir}; END=${7:-65000}
WORK=${KOMODO_WORK:-$HOME}
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOG=$OUT/marry.log
mkdir -p "$OUT"
exec > >(tee -a "$LOG") 2>&1
echo "[MARRY] start $(date -u)"
# shellcheck disable=SC1091
. "$WORK/venv/bin/activate"
pip install -q --no-deps "git+https://github.com/gemelo-ai/vocos@c859e3b7b534f3776a357983029d34170ddd6fc3"

python "$REPO/vocoder_head/dump_marriage_pairs.py" --kikiri "$WORK/kikiri" --ckpt "$CK" \
  --list "$LIST" --audio "$WAVS" --out "$OUT/pairs" || { echo "FAIL dump"; exit 1; }
echo "[MARRY] pairs: $(ls "$OUT/pairs" | wc -l)"

timeout 8h python "$REPO/vocoder_head/train_head_marriage.py" --kikiri "$WORK/kikiri" \
  --pairs "$OUT/pairs" --resume "$UNI" --steps "$END" --batch 16 --lr 5e-5 --p-pred 0.25 \
  --out "$OUT/head"; TS=$?
HEAD=$OUT/head/ckpt_mixed_final.pt
if [ $TS -ne 0 ] || [ ! -f "$HEAD" ]; then echo "FAIL train exit=$TS"; exit 1; fi

python "$REPO/vocoder_head/render_with_head.py" --kikiri "$WORK/kikiri" --ckpt "$CK" --first-stage "$FS" \
  --head "$HEAD" --audio "$WAVS" --text-file "$REPO/render/texts/long_form_en.txt" \
  --out "$OUT/married_probe.wav" || { echo "FAIL render"; exit 1; }
python "$REPO/gates/numeric_gate.py" "$OUT/married_probe.wav"
python "$REPO/gates/burst_gate.py" "$OUT/married_probe.wav"
echo "MARRY_DONE $(date -u)  probe: $OUT/married_probe.wav"
