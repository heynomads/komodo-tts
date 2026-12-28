#!/usr/bin/env python3
"""MARRIAGE: adapt the universal head to one cloned voice, with dialect exposure.

Resume the PRISTINE universal head (legacy forward, step 50k) and continue on
the clone's mixed pairs (vocoder_head/dump_marriage_pairs.py): every sample
randomly presents GT-extracted F0/N (75%) or the clone's PREDICTED F0/N (25%),
both mapped to the SAME real audio target, at a gentle LR (5e-5 vs 2e-4).

Rules learned the hard way:
  - short and gentle: on our first voice the ear-picked peak was +2,500 steps
    (50k -> 52.5k), with steady degradation after; per-voice runs later used
    ~15k mixed steps. Save stepped checkpoints and let a probe/ear pick.
  - GT-only or very short marriages (~2.5k GT steps) re-baked the exposure bias
    and produced disfluent audio on new voices.
  - the style crop comes from a DIFFERENT random segment than the target
    (otherwise the style path leaks pitch and the head learns a shortcut).
  - pred-dialect samples are NOT smoothed (keep the exact live texture); GT
    samples keep the smoothing augmentation.
  - every checkpoint is tagged {forward_version, style_space}.

Usage:
    python vocoder_head/train_head_marriage.py --kikiri $KOMODO_WORK/kikiri \
        --pairs /data/pairs_marriage --resume kvhead_universal_50k.pt \
        --steps 65000 --batch 16 --lr 5e-5 --p-pred 0.25 --out /data/kvhead_marriage
(--steps is the ABSOLUTE step to stop at; the universal checkpoint is at 50,000.)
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
from compat import import_styletts2_models, load_style_encoder_sd  # noqa: E402
from kvhead import KokoroVocosHead  # noqa: E402
from vocos.discriminators import MultiPeriodDiscriminator, MultiResolutionDiscriminator  # noqa: E402
from vocos.loss import (DiscriminatorLoss, FeatureMatchingLoss, GeneratorLoss,  # noqa: E402
                        MelSpecReconstructionLoss)

STYLE_SEG = 192  # fixed-length style crop, from a DIFFERENT segment than the target


def _smooth(x):
    k = random.choice([3, 5])
    if x.dim() == 1:
        x = x.unsqueeze(0).unsqueeze(0)
        return F.avg_pool1d(F.pad(x, (k // 2, k // 2), mode="replicate"), k, stride=1).squeeze(0).squeeze(0)
    return x


class MixedPairSet(torch.utils.data.Dataset):
    def __init__(self, d, seg_frames=240, p_pred=0.25):
        self.files = sorted(f for dd in d.split(":") for f in glob.glob(f"{dd}/pair_*.pt"))
        self.seg = seg_frames
        self.p_pred = p_pred

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        p = torch.load(self.files[i], weights_only=True)
        T = p["mel"].shape[1]
        seg = min(self.seg, (T // 2) * 2 - 2)
        s = random.randint(0, max(0, T - seg - 1))
        s -= s % 2
        is_pred = random.random() < self.p_pred
        if is_pred:
            f0, n = p["f0_pr"][s:s + seg].float(), p["n_pr"][s:s + seg].float()
        else:
            f0, n = p["f0_gt"][s:s + seg].float(), p["n_gt"][s:s + seg].float()
            if random.random() < 0.3:
                f0 = _smooth(f0)
            if random.random() < 0.3:
                n = _smooth(n)
        mel = p["mel"].float()
        if T < STYLE_SEG:
            mel_sty = mel.repeat(1, (STYLE_SEG // T) + 1)[:, :STYLE_SEG]
        else:
            ss = random.randint(0, T - STYLE_SEG)
            mel_sty = mel[:, ss:ss + STYLE_SEG]
        return (p["asr"][:, s // 2:(s + seg) // 2].float(), f0, n, mel[:, s:s + seg],
                p["wave"][s * 300:(s + seg) * 300].float(), mel_sty, float(is_pred), seg)


def collate(items):
    seg = min(x[-1] for x in items)
    return (torch.stack([x[0][:, :seg // 2] for x in items]), torch.stack([x[1][:seg] for x in items]),
            torch.stack([x[2][:seg] for x in items]), torch.stack([x[3][:, :seg] for x in items]),
            torch.stack([x[4][:seg * 300] for x in items]), torch.stack([x[5] for x in items]),
            torch.tensor([x[6] for x in items]))


def smooth_aug(x, p=0.3):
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
    ap.add_argument("--pairs", required=True, help="pair folder(s), ':'-separated")
    ap.add_argument("--resume", required=True, help="universal head checkpoint (legacy forward)")
    ap.add_argument("--steps", type=int, default=65000, help="absolute step to stop at")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--p-pred", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=2500)
    args = ap.parse_args()
    dev = "cuda"
    os.makedirs(args.out, exist_ok=True)
    StyleEncoder = import_styletts2_models(args.kikiri).StyleEncoder

    ds = MixedPairSet(args.pairs, p_pred=args.p_pred)
    print(f"pairs: {len(ds)}  p_pred={args.p_pred}", flush=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=8,
                                     collate_fn=collate, drop_last=True, persistent_workers=True)
    head = KokoroVocosHead().to(dev)
    styler = StyleEncoder(dim_in=64, style_dim=128, max_conv_dim=512).to(dev)
    mpd, mrd = MultiPeriodDiscriminator().to(dev), MultiResolutionDiscriminator().to(dev)
    mel_loss = MelSpecReconstructionLoss(sample_rate=24000).to(dev)
    gen_loss, disc_loss, fm_loss = GeneratorLoss(), DiscriminatorLoss(), FeatureMatchingLoss()
    opt_g = torch.optim.AdamW(list(head.parameters()) + list(styler.parameters()), lr=args.lr, betas=(0.8, 0.9))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=args.lr, betas=(0.8, 0.9))

    ck = torch.load(args.resume, map_location=dev, weights_only=True)
    assert ck.get("forward_version", "legacy") == KokoroVocosHead.FORWARD_VERSION, "forward-version mismatch"
    head.load_state_dict(ck["head"])
    load_style_encoder_sd(styler, ck["styler"])
    mpd.load_state_dict(ck["mpd"]); mrd.load_state_dict(ck["mrd"])
    opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
    step = ck["step"]
    for opt in (opt_g, opt_d):                       # gentle continuation: force the LR
        for g in opt.param_groups:
            g["lr"] = args.lr
    sch_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=0.999996)
    sch_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=0.999996)
    print(f"resumed at step {step}, lr forced to {args.lr}", flush=True)

    def save(tag):
        torch.save({"head": head.state_dict(), "styler": styler.state_dict(), "mpd": mpd.state_dict(),
                    "mrd": mrd.state_dict(), "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                    "step": step, "forward_version": KokoroVocosHead.FORWARD_VERSION,
                    "style_space": "joint_styler",
                    "styler_note": "style vectors MUST be computed with THIS checkpoint's styler",
                    "p_pred": args.p_pred}, f"{args.out}/ckpt_mixed_{tag}.pt")
        print(f"ckpt saved: ckpt_mixed_{tag}.pt", flush=True)

    t0, done = time.time(), 0
    while step < args.steps:
        for batch in dl:
            step += 1
            done += 1
            if step > args.steps:
                break
            asr, f0, n, mel, wav, mel_sty, is_pred = [x.to(dev, non_blocking=True) for x in batch]
            style = styler(mel_sty.unsqueeze(1))
            y = head(smooth_aug(asr), f0, n, style).squeeze(1)
            L = min(y.shape[-1], wav.shape[-1])
            y, wav_t = y[:, :L], wav[:, :L]

            yd = y.detach()
            real_mpd, fake_mpd, _, _ = mpd(y=wav_t, y_hat=yd)
            real_mrd, fake_mrd, _, _ = mrd(y=wav_t, y_hat=yd)
            l_d = disc_loss(real_mpd, fake_mpd)[0] + disc_loss(real_mrd, fake_mrd)[0]
            opt_d.zero_grad(); l_d.backward()
            torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 1000.)
            opt_d.step()

            _, fake_mpd_g, fmap_r_mpd, fmap_g_mpd = mpd(y=wav_t, y_hat=y)
            _, fake_mrd_g, fmap_r_mrd, fmap_g_mrd = mrd(y=wav_t, y_hat=y)
            l_mel = mel_loss(y, wav_t) * 45.0
            with torch.no_grad():                    # per-dialect diagnostics
                pm = is_pred > 0.5
                mel_pred = mel_loss(y[pm], wav_t[pm]).item() if pm.any() else float("nan")
                mel_gt = mel_loss(y[~pm], wav_t[~pm]).item() if (~pm).any() else float("nan")
            l_gen = gen_loss(fake_mpd_g)[0] + gen_loss(fake_mrd_g)[0]
            l_fm = fm_loss(fmap_r_mpd, fmap_g_mpd) * 2.0 + fm_loss(fmap_r_mrd, fmap_g_mrd) * 2.0
            opt_g.zero_grad(); (l_mel + l_gen + l_fm).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1000.)
            opt_g.step(); sch_g.step(); sch_d.step()

            if step % args.log_every == 0:
                print(f"step {step:7d} mel {l_mel.item() / 45:.4f} [gt {mel_gt:.4f} pred {mel_pred:.4f}] "
                      f"gen {l_gen.item():.3f} fm {l_fm.item():.3f} d {l_d.item():.3f} "
                      f"({done / (time.time() - t0):.2f} it/s)", flush=True)
            if step % args.ckpt_every == 0:
                save(str(step))
    save("final")
    print("MIXED_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
