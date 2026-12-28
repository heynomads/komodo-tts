#!/usr/bin/env python3
"""Default track: training config for a fine-tune of the official StyleTTS2-LibriTTS weights.

The config is the OFFICIAL LibriTTS config (Models/LibriTTS/config.yml from
yl4579/StyleTTS2-LibriTTS) with only our proven fine-tune overrides. The
defaults below ARE the champion recipe; training/train_official.sh also passes
every value explicitly so a run log shows what was used.

  pretrained_model            the official epochs_2nd_00020.pth
  second_stage_load_pretrained true, load_only_params true
      -> train_second.py loads the official checkpoint directly and never
         reads <log_dir>/first_stage.pth: stage 1 is SKIPPED on this track.
         (train_official.sh still copies the checkpoint to first_stage.pth,
         as our certified pipeline did; epochs_1st is unused.)
  epochs_2nd 20, batch_size 2, max_len 260, save_freq 1
  diff_epoch 2, joint_epoch 4  style diffusion trains from epoch 2; the
      decoder, the style encoder and the SLM critic only from epoch 4
  slmadv_params: min_len 120, max_len 160 (BELOW the data max_len),
      batch_percentage 1.0, scale 0.03   -> the critic actually fires
  lambda_F0 2.5                 the melody dial (docs/FINDINGS.md)

Code: the official StyleTTS2 repo (yl4579/StyleTTS2, MIT) at
5cedc71c333f8d8b8551ca59378bdcc7af4c9529 in an era-matched venv (torch 2.0.1
+ cu118 loads the checkpoint's old weight-norm names natively). Text front
end: espeak end to end (configs/styletts2_libritts/prep_espeak.py). Weights
terms: the LibriTTS checkpoint may be used commercially with open-access
speakers; otherwise state clearly that the speech is synthetic. Read the
model card yourself.

Environment (all optional except KOMODO_TRAIN_DIR):
    ST2_DIR          official StyleTTS2 checkout with Models/LibriTTS/{config.yml,epochs_2nd_00020.pth}
    KOMODO_TRAIN_DIR prepared folder (train_list.txt, val_list.txt, OOD_texts.txt, wavs/)
    EPOCHS_2ND       default 20  (EPOCHS_1ST default 8: unused on this track)
    MAXLEN           data max_len in frames, default 260 (fits batch 2 on an A100-40GB)
    LAMBDA_F0        pitch-loss weight, default 2.5 (upstream 1.0)
    LAMBDA_NORM      energy-loss weight, default 1.0
    SLM_MINLEN / SLM_MAXLEN / SLM_BP / SLM_SCALE   default 120 / 160 / 1.0 / 0.03
    PRETRAINED       override the warm-start checkpoint
    RESUME_CKPT      resume a stage-2 run (loads optimizer state too)

Prints CFG_OK ... and writes $KOMODO_TRAIN_DIR/config.yml.
"""
import os

import yaml


def _g(k, d):
    v = os.environ.get(k)
    return type(d)(v) if v not in (None, "") else d


ST2 = os.path.expanduser(os.environ.get("ST2_DIR", "~/StyleTTS2"))
T = os.path.expanduser(os.environ["KOMODO_TRAIN_DIR"])
c = yaml.safe_load(open(os.path.join(ST2, "Models/LibriTTS/config.yml")))
c["log_dir"] = os.path.join(T, "logs")
c["pretrained_model"] = os.path.expanduser(
    os.environ.get("PRETRAINED", os.path.join(ST2, "Models/LibriTTS/epochs_2nd_00020.pth")))
c["load_only_params"] = True
c["second_stage_load_pretrained"] = True
dp = c["data_params"]
dp["train_data"] = os.path.join(T, "train_list.txt")
dp["val_data"] = os.path.join(T, "val_list.txt")
dp["root_path"] = os.path.join(T, "wavs")
dp["OOD_data"] = os.path.join(T, "OOD_texts.txt")
c["epochs_1st"] = _g("EPOCHS_1ST", 8)
c["epochs_2nd"] = _g("EPOCHS_2ND", 20)
c["batch_size"] = 2
c["max_len"] = _g("MAXLEN", 260)
c["save_freq"] = 1
lp = c.setdefault("loss_params", {})
lp["diff_epoch"] = 2
lp["joint_epoch"] = 4
# The pitch/energy reconstruction terms are smooth-L1 = mean-seeking. Turning
# the pitch term UP pushes the predictor away from "predict the average melody".
lp["lambda_F0"] = _g("LAMBDA_F0", 2.5)
lp["lambda_norm"] = _g("LAMBDA_NORM", 1.0)
assert lp["diff_epoch"] < c["epochs_2nd"] and lp["joint_epoch"] < c["epochs_2nd"], \
    "diff_epoch and joint_epoch must be below epochs_2nd, or diffusion / the critic never train"
if "slmadv_params" in c:
    sp = c["slmadv_params"]
    sp["max_len"] = _g("SLM_MAXLEN", 160)
    sp["min_len"] = _g("SLM_MINLEN", 120)
    sp["batch_percentage"] = _g("SLM_BP", 1.0)
    sp["scale"] = _g("SLM_SCALE", 0.03)
    if sp["min_len"] > c["max_len"]:
        print(f"WARNING: SLM min_len {sp['min_len']} > data max_len {c['max_len']} — the critic will NEVER fire")
    if sp["max_len"] >= c["max_len"]:
        print("WARNING: SLM max_len >= data max_len — on a corpus of long clips the critic can silently "
              "skip every sample (docs/FINDINGS.md §1); set SLM_MAXLEN 120-160")
if os.environ.get("RESUME_CKPT"):
    c["pretrained_model"] = os.environ["RESUME_CKPT"]
    c["load_only_params"] = False
    c["second_stage_load_pretrained"] = True
yaml.safe_dump(c, open(os.path.join(T, "config.yml"), "w"))
print("CFG_OK slm", c.get("slmadv_params"), "maxlen", c["max_len"], "epochs", c["epochs_1st"], c["epochs_2nd"],
      "diff", lp["diff_epoch"], "joint", lp["joint_epoch"], "lamF0", lp["lambda_F0"], "lamN", lp["lambda_norm"],
      "| base =", os.path.basename(c["pretrained_model"]))
