#!/usr/bin/env python3
"""KOKORO TRACK. Write a resolved training config from configs/komodo_melody.yml.
(Default track: configs/styletts2_libritts/make_config.py.)

Fills in the data/checkpoint paths and applies the tuning knobs we used, all
from environment variables so a run is a parameter set, never a file edit.

    KOMODO_TRAIN_DIR   folder holding train_list.txt, val_list.txt,
                       OOD_texts.txt, wavs/ and kokoro_base.pth
                       (written by training/prep_corpus.py and
                       training/convert_kokoro_base.py)   [required]
    EPOCHS_1ST, EPOCHS_2ND  stage-1 / stage-2 epochs      (default 10 / 10)
    BATCH              batch size                         (default 4)
    MAXLEN             data max_len in frames (train_second default is 200)
    LAMBDA_F0          weight of the F0 (pitch) loss      (default 1.0)
                       "the melody dial": 2.5 won a blind test on a
                       StyleTTS2-family voice, see docs/FINDINGS.md
    LAMBDA_NORM        weight of the energy loss          (default 1.0)
    SLM_MINLEN, SLM_MAXLEN, SLM_BP, SLM_SCALE
                       SLM critic knobs. If the critic never fires, set
                       SLM_MAXLEN below MAXLEN (120-160) and SLM_BP=1.0.
    RESUME_CKPT        resume a stage-2 run from this checkpoint
    KOMODO_BASE_CONFIG base yml (default configs/komodo_melody.yml; the German
                       base uses german/config_german_base.yml)
    TRAIN_LIST         use this train list instead of <train dir>/train_list.txt
                       (e.g. a balanced subset for stage 2)

Usage:
    KOMODO_TRAIN_DIR=/data/myvoice python configs/make_config.py \
        [--pilot] [--out /data/myvoice/config.yml]

--pilot writes the 10-minute miniature used by training/pilot.sh:
one epoch per stage, diffusion and joint training from epoch 0, so every
loss is exercised before you pay for the full run.

Adapted from our StyleTTS2 config generator (cfg_official.py).
"""
import argparse
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def env(name, default, cast):
    v = os.environ.get(name)
    return cast(v) if v not in (None, "") else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("KOMODO_BASE_CONFIG") or os.path.join(HERE, "komodo_melody.yml"))
    ap.add_argument("--pilot", action="store_true",
                    help="1-epoch miniature with diffusion+joint from epoch 0")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    T = os.environ.get("KOMODO_TRAIN_DIR")
    if not T:
        raise SystemExit("set KOMODO_TRAIN_DIR to the prepared training folder")
    T = os.path.abspath(os.path.expanduser(T))

    base = a.base
    if not os.path.exists(base):                  # allow repo-relative paths
        base = os.path.join(os.path.dirname(HERE), a.base)
    c = yaml.safe_load(open(base))
    base_ckpt = os.path.join(T, "kokoro_base.pth")
    c["pretrained_model"] = base_ckpt
    c.setdefault("training", {})["pretrained_model"] = base_ckpt
    dp = c["data_params"]
    dp["train_data"] = os.path.abspath(os.environ.get("TRAIN_LIST") or os.path.join(T, "train_list.txt"))
    dp["val_data"] = os.path.join(T, "val_list.txt")
    dp["root_path"] = os.path.join(T, "wavs")
    dp["OOD_data"] = os.path.join(T, "OOD_texts.txt")

    c["epochs_1st"] = env("EPOCHS_1ST", c["epochs_1st"], int)
    c["epochs_2nd"] = env("EPOCHS_2ND", c["epochs_2nd"], int)
    c["epochs"] = c["epochs_2nd"]
    c["batch_size"] = env("BATCH", c["batch_size"], int)
    if os.environ.get("MAXLEN"):
        c["max_len"] = int(os.environ["MAXLEN"])

    lp = c["loss_params"]
    # The pitch/energy reconstruction terms are smooth-L1 = mean-seeking.
    # Raising LAMBDA_F0 pushes the predictor away from "predict the average".
    lp["lambda_F0"] = env("LAMBDA_F0", lp.get("lambda_F0", 1.0), float)
    lp["lambda_norm"] = env("LAMBDA_NORM", lp.get("lambda_norm", 1.0), float)

    sp = c.get("slmadv_params", {})
    sp["min_len"] = env("SLM_MINLEN", sp.get("min_len", 100), int)
    sp["max_len"] = env("SLM_MAXLEN", sp.get("max_len", 500), int)
    sp["batch_percentage"] = env("SLM_BP", sp.get("batch_percentage", 0.5), float)
    sp["scale"] = env("SLM_SCALE", sp.get("scale", 0.01), float)
    c["slmadv_params"] = sp

    if a.pilot:
        c["epochs"] = c["epochs_1st"] = c["epochs_2nd"] = 1
        c["training"]["epochs"] = 1
        lp["diff_epoch"] = 0
        lp["joint_epoch"] = 0
        c["log_dir"] = "logs/pilot"
    else:
        # Both stages are load-bearing; a value >= epochs_2nd silently skips them.
        assert lp["diff_epoch"] < c["epochs_2nd"], "diff_epoch must be < epochs_2nd"
        assert lp["joint_epoch"] < c["epochs_2nd"], "joint_epoch must be < epochs_2nd"
        assert lp["lambda_diff"] > 0 and lp["lambda_sty"] > 0, \
            "lambda_diff/lambda_sty = 0 trains no diffusion even when diff_epoch is set"

    if os.environ.get("RESUME_CKPT"):
        c["pretrained_model"] = os.path.abspath(os.environ["RESUME_CKPT"])
        c["load_only_params"] = False

    out = a.out or os.path.join(T, "config_pilot.yml" if a.pilot else "config.yml")
    yaml.safe_dump(c, open(out, "w"), sort_keys=False)
    print(f"CFG_OK -> {out}")
    print(f"  epochs {c['epochs_1st']}/{c['epochs_2nd']}  batch {c['batch_size']}  "
          f"diff_epoch {lp['diff_epoch']}  joint_epoch {lp['joint_epoch']}  "
          f"lambda_F0 {lp['lambda_F0']}  slm {sp}")


if __name__ == "__main__":
    main()
