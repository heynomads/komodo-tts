#!/usr/bin/env python3
"""Train the UNIVERSAL KokoroVocosHead on dumped LibriTTS-R pairs.

Quality stack (the Vocos recipe): mel reconstruction x45 + multi-period (MPD)
and multi-resolution (MRD) discriminators + feature matching x2. Extras:
  - smoothing augmentation on the conditioning features (random 3/5-tap box
    filter, p=0.3) so the head tolerates the smoother curves a predictor emits
  - a style encoder (StyleTTS2 architecture) trained JOINTLY from the GT mel;
    the head lives in ITS style space, not the TTS model's
  - fp32 throughout on purpose (no autocast)

The published universal checkpoint is step 50,000 of this script at the
defaults below on ~4.6k dev-clean pairs (an L40S ran ~1.34 it/s at batch 24).

Usage:
    python vocoder_head/train_head_gan.py --kikiri $KOMODO_WORK/kikiri \
        --pairs /data/pairs_libritts --out /data/kvhead_universal --steps 50000
"""
import argparse
import glob
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compat import import_styletts2_models  # noqa: E402
from kvhead import KokoroVocosHead  # noqa: E402
from vocos.discriminators import MultiPeriodDiscriminator, MultiResolutionDiscriminator  # noqa: E402
from vocos.loss import (DiscriminatorLoss, FeatureMatchingLoss, GeneratorLoss,  # noqa: E402
                        MelSpecReconstructionLoss)


class PairSet(torch.utils.data.Dataset):
    def __init__(self, d, seg_frames=240):
        self.files = sorted(glob.glob(f"{d}/pair_*.pt"))
        self.seg = seg_frames

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        p = torch.load(self.files[i], weights_only=True)
        T = p["mel"].shape[1]
        seg = min(self.seg, (T // 2) * 2 - 2)
        s = random.randint(0, max(0, T - seg - 1))
        s -= s % 2
        return (p["asr"][:, s // 2:(s + seg) // 2].float(), p["f0"][s:s + seg].float(),
                p["n"][s:s + seg].float(), p["mel"][:, s:s + seg].float(),
                p["wave"][s * 300:(s + seg) * 300].float(), seg)


def collate(items):
    seg = min(x[-1] for x in items)
    return (torch.stack([x[0][:, :seg // 2] for x in items]), torch.stack([x[1][:seg] for x in items]),
            torch.stack([x[2][:seg] for x in items]), torch.stack([x[3][:, :seg] for x in items]),
            torch.stack([x[4][:seg * 300] for x in items]))


def smooth_aug(x, p=0.3):
    """Random temporal smoothing of conditioning curves (train/inference mismatch fix)."""
    if random.random() > p:
        return x
    k = random.choice([3, 5])
    if x.dim() == 2:
        x = x.unsqueeze(1)
    x = F.avg_pool1d(F.pad(x, (k // 2, k // 2), mode="replicate"), k, stride=1)
    return x.squeeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kikiri", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default="")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    args = ap.parse_args()
    dev = args.device
    os.makedirs(args.out, exist_ok=True)
    StyleEncoder = import_styletts2_models(args.kikiri).StyleEncoder

    ds = PairSet(args.pairs)
    print(f"pairs: {len(ds)}", flush=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=8,
                                     collate_fn=collate, drop_last=True, persistent_workers=True)
    head = KokoroVocosHead().to(dev)
    styler = StyleEncoder(dim_in=64, style_dim=128, max_conv_dim=512).to(dev)
    mpd, mrd = MultiPeriodDiscriminator().to(dev), MultiResolutionDiscriminator().to(dev)
    mel_loss = MelSpecReconstructionLoss(sample_rate=24000).to(dev)
    gen_loss, disc_loss, fm_loss = GeneratorLoss(), DiscriminatorLoss(), FeatureMatchingLoss()
    opt_g = torch.optim.AdamW(list(head.parameters()) + list(styler.parameters()), lr=args.lr, betas=(0.8, 0.9))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=args.lr, betas=(0.8, 0.9))
    sch_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=0.999996)
    sch_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=0.999996)

    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=True)
        assert ck.get("forward_version", "legacy") == KokoroVocosHead.FORWARD_VERSION, "forward-version mismatch"
        head.load_state_dict(ck["head"]); styler.load_state_dict(ck["styler"])
        mpd.load_state_dict(ck["mpd"]); mrd.load_state_dict(ck["mrd"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)

    def save(path):
        torch.save({"head": head.state_dict(), "styler": styler.state_dict(), "mpd": mpd.state_dict(),
                    "mrd": mrd.state_dict(), "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                    "step": step, "forward_version": KokoroVocosHead.FORWARD_VERSION,
                    "style_space": "joint_styler"}, path)

    t0 = time.time()
    while step < args.steps:
        for batch in dl:
            step += 1
            if step > args.steps:
                break
            asr, f0, n, mel, wav = [x.to(dev, non_blocking=True) for x in batch]
            style = styler(mel.unsqueeze(1))
            y = head(smooth_aug(asr), smooth_aug(f0), smooth_aug(n), style).squeeze(1)
            L = min(y.shape[-1], wav.shape[-1])
            y, wav_t = y[:, :L], wav[:, :L]

            yd = y.detach()                                      # discriminator step
            real_mpd, fake_mpd, _, _ = mpd(y=wav_t, y_hat=yd)
            real_mrd, fake_mrd, _, _ = mrd(y=wav_t, y_hat=yd)
            l_d = disc_loss(real_mpd, fake_mpd)[0] + disc_loss(real_mrd, fake_mrd)[0]
            opt_d.zero_grad(); l_d.backward()
            torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 1000.)
            opt_d.step()

            _, fake_mpd_g, fmap_r_mpd, fmap_g_mpd = mpd(y=wav_t, y_hat=y)   # generator step
            _, fake_mrd_g, fmap_r_mrd, fmap_g_mrd = mrd(y=wav_t, y_hat=y)
            l_mel = mel_loss(y, wav_t) * 45.0
            l_gen = gen_loss(fake_mpd_g)[0] + gen_loss(fake_mrd_g)[0]
            l_fm = fm_loss(fmap_r_mpd, fmap_g_mpd) * 2.0 + fm_loss(fmap_r_mrd, fmap_g_mrd) * 2.0
            l_g = l_mel + l_gen + l_fm
            opt_g.zero_grad(); l_g.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1000.)
            opt_g.step(); sch_g.step(); sch_d.step()

            if step % args.log_every == 0:
                print(f"step {step:7d} mel {l_mel.item() / 45:.4f} gen {l_gen.item():.3f} fm {l_fm.item():.3f} "
                      f"d {l_d.item():.3f} ({step / (time.time() - t0):.2f} it/s)", flush=True)
            if step % args.ckpt_every == 0:
                # stepped checkpoints, kept forever — quality is non-monotonic
                save(f"{args.out}/ckpt_{step}.pt")
                print(f"ckpt saved @ {step}", flush=True)
    save(f"{args.out}/ckpt_final.pt")
    print("GAN_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
