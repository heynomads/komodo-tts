#!/usr/bin/env python3
"""Dump (asr, F0, N, mel, wave) training pairs for the universal vocoder head.

Mirrors the ground-truth path of kikiri's train_second.py EXACTLY:
  text_aligner + monotonic alignment -> asr features (Kokoro text encoder)
  JDC pitch extractor               -> F0
  log_norm of the mel               -> N (energy)
Everything is frozen. Style is NOT dumped: the head trains its own style
encoder jointly, from the dumped mel.

The config only needs to point at the aux models (ASR_config, ASR_path,
F0_path, PLBERT_dir — relative to kikiri's StyleTTS2 folder) and at
`pretrained_model` = a kokoro_base.pth from training/convert_kokoro_base.py
(the text encoder whose feature space the head will serve).

Usage:
    python vocoder_head/dump_features.py --kikiri $KOMODO_WORK/kikiri \
        --config /data/myvoice/config.yml --filelist /data/libritts_filelist.txt \
        --wav-root /data/LibriTTS_R/dev-clean --out /data/pairs_libritts [--device cuda]
Output: pair_000000.pt ... (fp16 tensors), ~4.6k pairs for dev-clean.
"""
import argparse
import os
import sys
from pathlib import Path

import torch
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kikiri", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--filelist", required=True)
    ap.add_argument("--wav-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    st2 = os.path.join(args.kikiri, "StyleTTS2")
    sys.path.insert(0, st2)
    os.chdir(st2)                       # aux-model paths in configs are relative to StyleTTS2/
    from models import build_model, load_ASR_models, load_F0_models
    from utils import recursive_munch, length_to_mask, log_norm, maximum_path
    from monotonic_align import mask_from_lens
    from meldataset import build_dataloader
    from Utils.PLBERT.util import load_plbert

    cfg = yaml.safe_load(open(args.config))
    device = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    text_aligner = load_ASR_models(cfg.get("ASR_path", "Utils/ASR/epoch_00080.pth"),
                                   cfg.get("ASR_config", "Utils/ASR/config.yml"))
    pitch_extractor = load_F0_models(cfg.get("F0_path", "Utils/JDC/bst.t7"))
    plbert = load_plbert(cfg.get("PLBERT_dir", "Utils/PLBERT/"))
    model = build_model(recursive_munch(cfg["model_params"]), text_aligner, pitch_extractor, plbert)
    base = torch.load(cfg["pretrained_model"], map_location="cpu", weights_only=False)["net"]
    te = {(k[7:] if k.startswith("module.") else k): v for k, v in base["text_encoder"].items()}
    model.text_encoder.load_state_dict(te)          # strict: must load fully
    for k in model:
        model[k].to(device).eval()
        for p in model[k].parameters():
            p.requires_grad = False
    n_down = model.text_aligner.n_down

    lines = [l.strip() for l in open(args.filelist, encoding="utf-8") if l.strip()]
    dl = build_dataloader(lines, args.wav_root, validation=True, batch_size=1,
                          num_workers=1, device=device, dataset_config={})

    kept, skipped = 0, 0
    with torch.no_grad():
        for batch in dl:
            if args.limit and kept >= args.limit:
                break
            waves = batch[0]
            texts, input_lengths, _, _, mels, mel_input_length, _ = [x.to(device) for x in batch[1:]]
            mask = length_to_mask(mel_input_length // (2 ** n_down)).to(device)
            text_mask = length_to_mask(input_lengths).to(texts.device)
            try:
                _, _, s2s_attn = model.text_aligner(mels, mask, texts)
                s2s_attn = s2s_attn.transpose(-1, -2)[..., 1:].transpose(-1, -2)
            except Exception:
                skipped += 1
                continue
            mask_ST = mask_from_lens(s2s_attn, input_lengths, mel_input_length // (2 ** n_down))
            s2s_attn_mono = maximum_path(s2s_attn, mask_ST)
            t_en = model.text_encoder(texts, input_lengths, text_mask)
            asr = t_en @ s2s_attn_mono                          # [1, 512, T/2]

            T = int(mel_input_length[0].item())
            mel = mels[0, :, :T]                                # [80, T]
            asr = asr[0, :, : T // 2]
            gt = mel.unsqueeze(0).unsqueeze(1)                  # [1, 1, 80, T]
            F0_real, _, _ = model.pitch_extractor(gt)
            N_real = log_norm(gt).squeeze(1)
            wave = torch.from_numpy(waves[0]).float()[: T * 300]  # hop-300 alignment
            if wave.abs().max() < 1e-4 or T < 80:
                skipped += 1
                continue
            torch.save({"asr": asr.cpu().half(), "f0": F0_real[0, :T].cpu().half(),
                        "n": N_real[0, :T].cpu().half(), "mel": mel.cpu().half(),
                        "wave": wave.cpu().half()}, out / f"pair_{kept:06d}.pt")
            kept += 1
            if kept % 200 == 0:
                print(f"  dumped {kept} (skipped {skipped})", flush=True)
    print(f"DUMP_DONE kept={kept} skipped={skipped} -> {out}")


if __name__ == "__main__":
    main()
