#!/usr/bin/env python3
"""Make the SLM critic OBSERVABLE: print SLMADV_FIRED n=<count> every 25 fires.

StyleTTS2's SLM adversarial loss (Modules/slmadv.py, a WavLM judge — the only
loss that trains the predicted-prosody path against a perceptual critic)
returns None and is skipped silently whenever its internal length/batch
filters reject every sample. We found three configurations where it never
fired for a whole run without a single warning (docs/FINDINGS.md §1).

After patching, gate the run on the COUNT, not on "fires > 0": one run that
fired 93 times looked alive but was ~2% of the dose of the first run that
audibly improved (4,851 fires) †. Fires only start at joint_epoch, so a guard
must know when joint training began (a 12-minute guard once killed a healthy
run). training/train_official.sh fails a run with 0 fire lines and warns under
1,000 lines (one line is printed per 25 fires).

Works on both tracks (the file is the same in both trees):
  default track:  python patches/instrument_slm_critic.py <official StyleTTS2 checkout>
                  (yl4579/StyleTTS2 @ 5cedc71c333f8d8b8551ca59378bdcc7af4c9529)
  Kokoro track:   python patches/instrument_slm_critic.py $KOMODO_WORK/kikiri/StyleTTS2
Matches by exact text and refuses to patch if the file layout changed.
(† = measured on our internal voices; see README.)
"""
import os
import py_compile
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "."
p = os.path.join(root, "Modules", "slmadv.py")
s = open(p).read()
assert "SLMADV_FIRED" not in s, "already instrumented"
head = "class SLMAdversarialLoss(torch.nn.Module):"
assert head in s, "class not found"
s = s.replace(head, '_FIRE = {"n": 0}\n' + head, 1)
m = re.search(r"\n(\s+)return d_loss, gen_loss, y_pred\.detach\(\)\.cpu\(\)\.numpy\(\)", s)
assert m, "final return not found — file layout changed"
ind = m.group(1)
s = s.replace(m.group(0),
              f"\n{ind}_FIRE['n'] += 1\n"
              f"{ind}if _FIRE['n'] % 25 == 1:\n"
              f"{ind}    print(f'SLMADV_FIRED n={{_FIRE[\"n\"]}}', flush=True)\n"
              f"{ind}return d_loss, gen_loss, y_pred.detach().cpu().numpy()", 1)
open(p, "w").write(s)
py_compile.compile(p, doraise=True)
print(f"instrumented {p}")
