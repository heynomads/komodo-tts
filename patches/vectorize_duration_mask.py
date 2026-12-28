#!/usr/bin/env python3
"""Vectorize the duration-target mask build in StyleTTS2's train_second.py.

Original (per step: ~text_len x batch tiny GPU writes, each a host sync —
on our German base run stage 2 sat at ~2% GPU and 13-20 s/step):

    _s2s_trg = torch.zeros_like(_s2s_pred)
    for p in range(_s2s_trg.shape[0]):
        _s2s_trg[p, : _text_input[p]] = 1

Vectorized (one sync-free tensor op, identical result incl. clamping):

    _cols = torch.arange(_s2s_pred.shape[1], device=_s2s_pred.device)
    _s2s_trg = (_cols.unsqueeze(0) < _text_input.unsqueeze(1)).float()

Row p gets 1s in columns [0, _text_input[p]); values >= width fill the row,
the same as the original slice clamping. Backs up the file, compile-checks,
and restores the backup if the result does not compile.

Usage:  python patches/vectorize_duration_mask.py $KOMODO_WORK/kikiri/StyleTTS2
"""
import os
import py_compile
import shutil
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "."
F = os.path.join(root, "train_second.py")
src = open(F).read()

OLD = (
    "                _s2s_trg = torch.zeros_like(_s2s_pred)\n"
    "                for p in range(_s2s_trg.shape[0]):\n"
    "                    _s2s_trg[p, : _text_input[p]] = 1\n"
)
NEW = (
    "                _cols = torch.arange(_s2s_pred.shape[1], device=_s2s_pred.device)\n"
    "                _s2s_trg = (_cols.unsqueeze(0) < _text_input.unsqueeze(1)).float()\n"
)

n = src.count(OLD)
if n != 1:
    print(f"ABORT: expected exactly 1 match of the loop block, found {n}. No change made.")
    sys.exit(1)

shutil.copyfile(F, F + ".bak")
open(F, "w").write(src.replace(OLD, NEW))
try:
    py_compile.compile(F, doraise=True)
except py_compile.PyCompileError as e:
    shutil.copyfile(F + ".bak", F)
    print("ABORT: patched file failed to compile, restored from backup.\n", e)
    sys.exit(1)
print("PATCH_OK: duration-mask vectorized, file compiles, backup at train_second.py.bak")
