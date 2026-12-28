#!/usr/bin/env python3
"""Replace StyleTTS2's lenient load_checkpoint with one that cannot lie.

The upstream loader prints "<module> loaded" and calls
load_state_dict(strict=False). Stage-2 checkpoints store every key under a
DataParallel `module.` prefix, the loader looks them up bare, and strict=False
swallows the total mismatch: it printed "predictor loaded" while loading ZERO
tensors, and every "resume" we ran trained a blank model (docs/FINDINGS.md §2).

The replacement:
  - strips a leading `module.` from every key,
  - loads with strict=False (so torch's weight-norm compatibility hook can
    still translate old weight_g/weight_v names) and counts what actually
    landed: matched = own tensors - missing tensors,
  - prints "<module> loaded (n/m tensors matched)" — training/smoke_train.sh
    greps for exactly this line,
  - raises if any module present in the checkpoint matched < 90%.

Written for this release from the fix we deployed on our boxes; the original
was an in-place edit that was never saved as a separate script.

Usage:  python patches/strict_checkpoint_loader.py $KOMODO_WORK/kikiri/StyleTTS2
"""
import os
import py_compile
import shutil
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "."
F = os.path.join(root, "models.py")
src = open(F).read()

OLD = '''def load_checkpoint(model, optimizer, path, load_only_params=True, ignore_modules=[]):
    state = torch.load(path, map_location="cpu")
    params = state["net"]
    for key in model:
        if key in params and key not in ignore_modules:
            print("%s loaded" % key)
            model[key].load_state_dict(params[key], strict=False)
'''

NEW = '''def load_checkpoint(model, optimizer, path, load_only_params=True, ignore_modules=[], min_match=0.90):
    # KOMODO strict loader: strip DataParallel prefixes, count what really loads,
    # refuse to continue below min_match (the phantom-load guard).
    state = torch.load(path, map_location="cpu", weights_only=False)
    params = state["net"]
    for key in model:
        if key in params and key not in ignore_modules:
            sd = {(k[7:] if k.startswith("module.") else k): v for k, v in params[key].items()}
            own = model[key].state_dict()
            res = model[key].load_state_dict(sd, strict=False)
            matched = len(own) - len(res.missing_keys)
            print("%s loaded (%d/%d tensors matched)" % (key, matched, len(own)), flush=True)
            if len(own) and matched < min_match * len(own):
                raise RuntimeError(
                    "PHANTOM LOAD: %s matched %d/%d tensors from %s (missing e.g. %s)"
                    % (key, matched, len(own), path, list(res.missing_keys)[:3]))
'''

if "KOMODO strict loader" in src:
    print("already patched")
    sys.exit(0)
if src.count(OLD) != 1:
    print(f"ABORT: expected exactly 1 match of upstream load_checkpoint, found {src.count(OLD)}. No change.")
    sys.exit(1)
shutil.copyfile(F, F + ".bak")
open(F, "w").write(src.replace(OLD, NEW))
try:
    py_compile.compile(F, doraise=True)
except py_compile.PyCompileError as e:
    shutil.copyfile(F + ".bak", F)
    print("ABORT: patched file failed to compile, restored.\n", e)
    sys.exit(1)
print("PATCH_OK: strict load_checkpoint installed, backup at models.py.bak")
