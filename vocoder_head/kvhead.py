#!/usr/bin/env python3
"""KokoroVocosHead: a Vocos-class decoder for Kokoro with NO F0 sine source.

Kokoro's decoder (iSTFTNet with an NSF-style harmonic source) builds a sine
excitation from the predicted F0. Stock Kokoro voices carry a faint buzz in
quiet passages and sentence ends that post-processing and decoder fine-tunes
did not remove; the official StyleTTS2-LibriTTS weights (same architecture,
same decoder) do not have it, so we trace it to the Kokoro weights lineage,
not to the oscillator itself (docs/VOCODER_HEAD.md). This head replaces the
decoder: it consumes the SAME four signals and predicts STFT coefficients
instead, with no oscillator at all:

  asr   [B, 512, T/2]  text features aligned to audio (half mel rate)
  f0    [B, T]         pitch curve — a conditioning feature only
  n     [B, T]         energy curve
  style [B, 128]       acoustic style (from the head's own jointly-trained
                       style encoder, NOT from the TTS model's style space)

  -> Conv1d embed -> 8 x ConvNeXt blocks with per-layer FiLM from style
  -> ISTFT head (n_fft 1200, hop 300) -> 24 kHz waveform.   ~16M parameters.

FORWARD_VERSION "legacy" (f0 / 400, raw n) is the exact input math the
published universal checkpoint was trained with. We once edited the forward
in place (per-utterance instance-norm of f0/n) and silently broke every
checkpoint trained before the edit; a later audit traced a catastrophe to it.
Rule: never edit this forward — add a new class with a new version tag, and
store the tag in every checkpoint (`forward_version`).

Building blocks (ConvNeXtBlock, ISTFTHead) come from Vocos (MIT):
    pip install --no-deps git+https://github.com/gemelo-ai/vocos@c859e3b7b534f3776a357983029d34170ddd6fc3
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from vocos.heads import ISTFTHead
from vocos.modules import ConvNeXtBlock


class KokoroVocosHead(nn.Module):
    FORWARD_VERSION = "legacy"  # f0/400, raw n — matches the universal 50k checkpoint

    def __init__(self, dim=512, num_layers=8, n_fft=1200, hop=300, style_dim=128):
        super().__init__()
        # inputs: asr(512, upsampled x2) + f0(1) + n(1) -> embed to dim
        self.embed = nn.Conv1d(512 + 2, dim, kernel_size=7, padding=3)
        # style conditioning: FiLM (per-layer scale/shift from the style vector)
        self.style_film = nn.Linear(style_dim, num_layers * dim * 2)
        self.norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([
            ConvNeXtBlock(dim=dim, intermediate_dim=dim * 3, layer_scale_init_value=1 / num_layers)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(dim)
        self.head = ISTFTHead(dim=dim, n_fft=n_fft, hop_length=hop, padding="same")
        self.num_layers = num_layers
        self.dim = dim

    def forward(self, asr, f0, n, style):
        T = f0.shape[-1]
        x_asr = F.interpolate(asr.float(), size=T, mode="nearest")
        x = torch.cat([x_asr, (f0.float() / 400.0).unsqueeze(1), n.float().unsqueeze(1)], dim=1)
        x = self.embed(x)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        film = self.style_film(style.float()).view(-1, self.num_layers, 2, self.dim)
        for i, block in enumerate(self.blocks):
            x = x * (1 + film[:, i, 0, :].unsqueeze(-1)) + film[:, i, 1, :].unsqueeze(-1)
            x = block(x, cond_embedding_id=None)
        x = self.final_norm(x.transpose(1, 2))           # head is time-major
        return self.head(x).unsqueeze(1)                 # [B, 1, samples]


# Older scripts imported this name; keep it as an alias.
KokoroVocosHeadLegacy = KokoroVocosHead


if __name__ == "__main__":
    m = KokoroVocosHead()
    T = 160
    with torch.no_grad():
        y = m(torch.randn(1, 512, T // 2), torch.full((1, T), 180.0), torch.randn(1, T), torch.randn(1, 128))
    print("params:", sum(p.numel() for p in m.parameters()) // 1000, "k | out", tuple(y.shape),
          "| expected samples", T * 300)
    print("HEAD_SMOKE_OK")
