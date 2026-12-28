# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
# The network is StyleTTS 2 by Yinghao Aaron Li et al. (MIT, see NOTICE), rewritten for speaking only: no training
# code, no discriminators, no aligner, plain convolutions (weight norm is folded in when a voice is exported).
"""The Komodo network: text -> style -> melody and timing -> 24 kHz audio, one sentence at a time."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 24000
FRAME = 600                 # samples per duration frame (25 ms)
MAX_TOKENS = 512            # the text model's position limit
STYLE = 128                 # one style half: [0:128] = sound, [128:256] = melody
VOICED_HZ = 30.0            # predicted pitch above this counts as voiced


# ---------------------------------------------------------------- text model (a small ALBERT over phonemes)

class PhonemeBert(nn.Module):
    """12 passes through one shared transformer layer (ALBERT), 768 wide."""

    def __init__(self, vocab=178, embed=128, hidden=768, heads=12, inner=2048, layers=12):
        super().__init__()
        self.layers, self.heads = layers, heads
        self.word = nn.Embedding(vocab, embed)
        self.position = nn.Embedding(MAX_TOKENS, embed)
        self.token_type = nn.Parameter(torch.zeros(embed))
        self.embed_norm = nn.LayerNorm(embed, eps=1e-12)
        self.project = nn.Linear(embed, hidden)
        self.query, self.key, self.value = (nn.Linear(hidden, hidden) for _ in range(3))
        self.dense = nn.Linear(hidden, hidden)
        self.attention_norm = nn.LayerNorm(hidden, eps=1e-12)
        self.ffn, self.ffn_out = nn.Linear(hidden, inner), nn.Linear(inner, hidden)
        self.ffn_norm = nn.LayerNorm(hidden, eps=1e-12)

    def forward(self, tokens):
        b, n = tokens.shape
        x = self.word(tokens) + self.position(torch.arange(n, device=tokens.device)) + self.token_type
        x = self.project(self.embed_norm(x))
        split = lambda t: t.view(b, n, self.heads, -1).transpose(1, 2)
        for _ in range(self.layers):
            a = F.scaled_dot_product_attention(split(self.query(x)), split(self.key(x)), split(self.value(x)))
            x = self.attention_norm(x + self.dense(a.transpose(1, 2).reshape(b, n, -1)))
            # upstream's config has no hidden_act, so ALBERT's default "gelu_new" (tanh form) applies
            x = self.ffn_norm(x + self.ffn_out(F.gelu(self.ffn(x), approximate="tanh")))
        return x


# ---------------------------------------------------------------- shared blocks

class AdaIN(nn.Module):
    """Instance norm whose scale and shift come from the style vector."""

    def __init__(self, style, channels):
        super().__init__()
        self.fc = nn.Linear(style, channels * 2)

    def forward(self, x, s):
        gamma, beta = self.fc(s).unsqueeze(-1).chunk(2, dim=1)
        return (1 + gamma) * F.instance_norm(x) + beta


class AdaLayerNorm(nn.Module):
    """Layer norm over the last dimension, scaled and shifted by the style vector."""

    def __init__(self, style, channels):
        super().__init__()
        self.channels = channels
        self.fc = nn.Linear(style, channels * 2)

    def forward(self, x, s):
        gamma, beta = self.fc(s).unsqueeze(1).chunk(2, dim=-1)
        return (1 + gamma) * F.layer_norm(x, (self.channels,)) + beta


class AdaINResBlock(nn.Module):
    def __init__(self, dim_in, dim_out, style, upsample=False):
        super().__init__()
        self.upsample = upsample
        self.conv1 = nn.Conv1d(dim_in, dim_out, 3, 1, 1)
        self.conv2 = nn.Conv1d(dim_out, dim_out, 3, 1, 1)
        self.norm1, self.norm2 = AdaIN(style, dim_in), AdaIN(style, dim_out)
        self.conv1x1 = nn.Conv1d(dim_in, dim_out, 1, bias=False) if dim_in != dim_out else None
        self.pool = nn.ConvTranspose1d(dim_in, dim_in, 3, 2, 1, 1, groups=dim_in) if upsample else None

    def forward(self, x, s):
        h = F.leaky_relu(self.norm1(x, s), 0.2)
        if self.upsample:
            h, x = self.pool(h), x.repeat_interleave(2, dim=-1)
        h = self.conv2(F.leaky_relu(self.norm2(self.conv1(h), s), 0.2))
        if self.conv1x1 is not None:
            x = self.conv1x1(x)
        return (h + x) / math.sqrt(2)


class ChannelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma, self.beta = nn.Parameter(torch.ones(channels)), nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        return F.layer_norm(x.transpose(1, -1), self.gamma.shape, self.gamma, self.beta).transpose(1, -1)


# ---------------------------------------------------------------- text encoder, melody and timing

class TextEncoder(nn.Module):
    def __init__(self, channels=512, symbols=178, depth=3):
        super().__init__()
        self.embedding = nn.Embedding(symbols, channels)
        self.cnn = nn.ModuleList(nn.Sequential(nn.Conv1d(channels, channels, 5, padding=2), ChannelNorm(channels),
                                               nn.LeakyReLU(0.2)) for _ in range(depth))
        self.lstm = nn.LSTM(channels, channels // 2, 1, batch_first=True, bidirectional=True)

    def forward(self, tokens):
        x = self.embedding(tokens).transpose(1, 2)
        for block in self.cnn:
            x = block(x)
        return self.lstm(x.transpose(1, 2))[0].transpose(1, 2)


class Prosody(nn.Module):
    """How long every sound lasts, and the pitch and loudness curves over the sentence."""

    def __init__(self, style=STYLE, d=512, depth=3, max_dur=50):
        super().__init__()
        lstm = lambda: nn.LSTM(d + style, d // 2, 1, batch_first=True, bidirectional=True)
        self.lstms = nn.ModuleList(m for _ in range(depth) for m in (lstm(), AdaLayerNorm(style, d)))
        self.lstm, self.shared = lstm(), lstm()
        self.duration_proj = nn.Linear(d, max_dur)
        curve = lambda: nn.ModuleList([AdaINResBlock(d, d, style), AdaINResBlock(d, d // 2, style, upsample=True),
                                       AdaINResBlock(d // 2, d // 2, style)])
        self.F0, self.N = curve(), curve()
        self.F0_proj, self.N_proj = nn.Conv1d(d // 2, 1, 1), nn.Conv1d(d // 2, 1, 1)

    def encode(self, text, s):
        style = s.unsqueeze(1).expand(-1, text.shape[1], -1)
        x = torch.cat([text, style], dim=-1)
        for lstm, norm in zip(self.lstms[::2], self.lstms[1::2]):
            x = torch.cat([norm(lstm(x)[0], s), style], dim=-1)
        return x

    def durations(self, encoded, speed, max_pace=None):
        """Frames per phoneme. max_pace (phonemes per second): a take planned faster is stretched to exactly that pace,
        and rounded so that its total stays right (rounding each sound alone swallows a small stretch). The first and
        last phoneme carry the silence at both ends: they are neither counted nor stretched."""
        raw = torch.sigmoid(self.duration_proj(self.lstm(encoded)[0])).sum(-1)[0] / speed
        d = torch.round(raw).clamp(min=1).long()
        if max_pace and len(d) > 2:
            inner = len(d) - 2
            if inner / (float(d[1:-1].sum()) * FRAME / SAMPLE_RATE) > max_pace:
                want = inner / max_pace * SAMPLE_RATE / FRAME                 # frames for the inner phonemes
                total = torch.round(torch.cumsum(raw[1:-1] * (want / float(raw[1:-1].sum())), 0))
                d[1:-1] = torch.diff(total, prepend=total.new_zeros(1)).clamp(min=1).long()
        return d

    def curves(self, frames, s):
        x = self.shared(frames)[0].transpose(1, 2)
        pitch, energy = x, x
        for block in self.F0:
            pitch = block(pitch, s)
        for block in self.N:
            energy = block(energy, s)
        return self.F0_proj(pitch).squeeze(1), self.N_proj(energy).squeeze(1)


# ---------------------------------------------------------------- style diffusion

class StyleBlock(nn.Module):
    def __init__(self, features, style, heads=8, head=64, multiplier=2):
        super().__init__()
        self.heads = heads
        self.norm, self.norm_context = AdaLayerNorm(style, features), AdaLayerNorm(style, features)
        self.to_q = nn.Linear(features, heads * head, bias=False)
        self.to_kv = nn.Linear(features, heads * head * 2, bias=False)
        self.to_out = nn.Linear(heads * head, features)
        self.ff_in, self.ff_out = nn.Linear(features, features * multiplier), nn.Linear(features * multiplier, features)

    def forward(self, x, s):
        b, n, _ = x.shape
        split = lambda t: t.view(b, n, self.heads, -1).transpose(1, 2)
        k, v = self.to_kv(self.norm_context(x, s)).chunk(2, dim=-1)
        a = F.scaled_dot_product_attention(split(self.to_q(self.norm(x, s))), split(k), split(v))
        x = self.to_out(a.transpose(1, 2).reshape(b, n, -1)) + x
        return self.ff_out(F.gelu(self.ff_in(x))) + x


class StyleDiffusion(nn.Module):
    """Draws the style of a sentence from its text and a reference style (Karras schedule, ADPM2 sampler)."""

    def __init__(self, sigma_data, channels=STYLE * 2, context=768, layers=3):
        super().__init__()
        width = channels + context
        self.sigma_data = sigma_data
        self.blocks = nn.ModuleList(StyleBlock(width, channels) for _ in range(layers))
        self.out = nn.Conv1d(width, channels, 1)
        self.map1, self.map2 = nn.Linear(width, width), nn.Linear(width, width)
        self.time_weights = nn.Parameter(torch.zeros(channels // 2))
        self.time = nn.Linear(channels + 1, width)
        self.features = nn.Linear(channels, width)

    def denoise(self, x, sigma, embedding, ref):
        sd = self.sigma_data
        total = sigma ** 2 + sd ** 2
        t = x.new_tensor([[math.log(sigma) * 0.25]])
        f = t * self.time_weights * 2 * math.pi
        mapping = F.gelu(self.time(torch.cat([t, f.sin(), f.cos()], dim=-1))) + F.gelu(self.features(ref))
        mapping = F.gelu(self.map2(F.gelu(self.map1(mapping)))).unsqueeze(1)
        h = torch.cat([(x * total ** -0.5).unsqueeze(1).expand(-1, embedding.shape[1], -1), embedding], dim=-1)
        for block in self.blocks:
            h = block(h + mapping, ref)
        h = self.out(h.mean(dim=1).unsqueeze(-1)).squeeze(-1)
        return x * (sd ** 2 / total) + h * (sigma * sd * total ** -0.5)

    def sample(self, embedding, ref, steps, rng, sigma_min=0.0001, sigma_max=3.0, rho=9.0):
        draw = lambda: torch.randn((1, ref.shape[-1]), generator=rng).to(ref)
        lo, hi = sigma_min ** (1 / rho), sigma_max ** (1 / rho)
        sigmas = [(hi + i / (steps - 1) * (lo - hi)) ** rho for i in range(steps)]
        x = draw() * sigmas[0]
        for now, nxt in zip(sigmas, sigmas[1:]):
            up = math.sqrt(nxt ** 2 * (now ** 2 - nxt ** 2) / now ** 2)
            down = math.sqrt(nxt ** 2 - up ** 2)
            mid = (now + down) / 2
            x_mid = x + (x - self.denoise(x, now, embedding, ref)) / now * (mid - now)
            x = x + (x_mid - self.denoise(x_mid, mid, embedding, ref)) / mid * (down - now) + draw() * up
        return x


# ---------------------------------------------------------------- decoder (HiFi-GAN with a harmonic source)

def snake(x, alpha):
    return x + torch.sin(alpha * x).square() / alpha


class SnakeResBlock(nn.Module):
    def __init__(self, channels, kernel, style, dilations=(1, 3, 5)):
        super().__init__()
        conv = lambda d: nn.Conv1d(channels, channels, kernel, padding=(kernel - 1) * d // 2, dilation=d)
        self.convs1 = nn.ModuleList(conv(d) for d in dilations)
        self.convs2 = nn.ModuleList(conv(1) for _ in dilations)
        self.adain1 = nn.ModuleList(AdaIN(style, channels) for _ in dilations)
        self.adain2 = nn.ModuleList(AdaIN(style, channels) for _ in dilations)
        self.alpha1 = nn.ParameterList(torch.ones(1, channels, 1) for _ in dilations)
        self.alpha2 = nn.ParameterList(torch.ones(1, channels, 1) for _ in dilations)

    def forward(self, x, s):
        for c1, c2, n1, n2, a1, a2 in zip(self.convs1, self.convs2, self.adain1, self.adain2, self.alpha1, self.alpha2):
            x = x + c2(snake(n2(c1(snake(n1(x, s), a1)), s), a2))
        return x


class HarmonicSource(nn.Module):
    """Nine harmonics of the pitch curve plus noise: what the generator turns into a voice."""

    def __init__(self, hop, harmonics=9, amplitude=0.1, noise=0.003, voiced_above=10.0):
        super().__init__()
        self.hop, self.harmonics, self.amplitude, self.noise = hop, harmonics, amplitude, noise
        self.voiced_above = voiced_above
        self.l_linear = nn.Linear(harmonics, 1)

    def forward(self, pitch, rng):
        n = pitch.shape[-1]
        k = torch.arange(1, self.harmonics + 1, device=pitch.device, dtype=pitch.dtype)
        # the curve is constant inside a frame, so one phase step per frame is enough (upstream works per sample and
        # draws a random start phase, but its down-sampling skips the one sample that carries it)
        turn = (pitch.unsqueeze(1) * k.view(1, -1, 1) / SAMPLE_RATE) % 1
        phase = torch.cumsum(turn, dim=-1) * 2 * math.pi * self.hop
        sines = torch.sin(F.interpolate(phase, scale_factor=self.hop, mode="linear")) * self.amplitude
        voiced = (pitch > self.voiced_above).to(pitch).repeat_interleave(self.hop, dim=-1).unsqueeze(1)
        level = voiced * self.noise + (1 - voiced) * self.amplitude / 3
        grain = torch.randn((1, n * self.hop, self.harmonics), generator=rng).to(pitch).transpose(1, 2)
        source = sines * voiced + level * grain
        return torch.tanh(self.l_linear(source.transpose(1, 2))).transpose(1, 2)


class Generator(nn.Module):
    def __init__(self, style=STYLE, channels=512, rates=(10, 5, 3, 2), up_kernels=(20, 10, 6, 4), kernels=(3, 7, 11)):
        super().__init__()
        self.kernels = len(kernels)
        self.source = HarmonicSource(math.prod(rates))
        self.ups, self.noise_convs, self.noise_res, self.resblocks = (nn.ModuleList() for _ in range(4))
        self.alphas = nn.ParameterList([torch.ones(1, channels, 1)])
        for i, (u, k) in enumerate(zip(rates, up_kernels)):
            c = channels // 2 ** (i + 1)
            self.ups.append(nn.ConvTranspose1d(c * 2, c, k, u, padding=u // 2 + u % 2, output_padding=u % 2))
            rest = math.prod(rates[i + 1:])
            last = i + 1 == len(rates)
            self.noise_convs.append(nn.Conv1d(1, c, 1) if last else
                                    nn.Conv1d(1, c, rest * 2, stride=rest, padding=(rest + 1) // 2))
            self.noise_res.append(SnakeResBlock(c, 11 if last else 7, style))
            self.resblocks.extend(SnakeResBlock(c, kk, style) for kk in kernels)
            self.alphas.append(torch.ones(1, c, 1))
        self.conv_post = nn.Conv1d(c, 1, 7, padding=3)

    def forward(self, x, s, pitch, rng):
        source = self.source(pitch, rng)
        for i, up in enumerate(self.ups):
            x = up(snake(x, self.alphas[i])) + self.noise_res[i](self.noise_convs[i](source), s)
            blocks = self.resblocks[i * self.kernels:(i + 1) * self.kernels]
            x = sum(block(x, s) for block in blocks) / self.kernels
        return torch.tanh(self.conv_post(snake(x, self.alphas[-1])))


class Decoder(nn.Module):
    def __init__(self, dim=512, style=STYLE, wide=1024):
        super().__init__()
        self.encode = AdaINResBlock(dim + 2, wide, style)
        self.decode = nn.ModuleList([*(AdaINResBlock(wide + 66, wide, style) for _ in range(3)),
                                     AdaINResBlock(wide + 66, dim, style, upsample=True)])
        self.F0_conv, self.N_conv = nn.Conv1d(1, 1, 3, 2, 1), nn.Conv1d(1, 1, 3, 2, 1)
        self.asr_res = nn.Conv1d(dim, 64, 1)
        self.generator = Generator(style)

    def forward(self, text, pitch, energy, s, rng):
        f, n = self.F0_conv(pitch.unsqueeze(1)), self.N_conv(energy.unsqueeze(1))
        x = self.encode(torch.cat([text, f, n], dim=1), s)
        skip = self.asr_res(text)
        for block in self.decode:
            x = block(torch.cat([x, skip, f, n], dim=1), s)
        return self.generator(x, s, pitch, rng)


# ---------------------------------------------------------------- the whole voice

class KomodoModel(nn.Module):
    def __init__(self, sigma_data=0.2):
        super().__init__()
        self.bert = PhonemeBert()
        self.bert_encoder = nn.Linear(768, 512)
        self.text_encoder = TextEncoder()
        self.prosody = Prosody()
        self.diffusion = StyleDiffusion(sigma_data)
        self.decoder = Decoder()

    @torch.inference_mode()
    def melody(self, tokens, ref, rng, *, keep=None, speed=1.0, max_pace=None, steps=10, alpha=0.3, beta=0.7):
        """Phoneme ids and a reference style -> everything the decoder needs. alpha / beta: share of the drawn style
        in the sound half / the melody half; the rest comes from the reference. keep: the caller only wants the first
        `keep` phonemes, so "samples" says where they end. max_pace: phonemes per second; a take planned faster is
        slowed to it (the first and last phoneme carry the silence at both ends, so they are left out of the count)."""
        device = next(self.parameters()).device
        tokens, ref = torch.as_tensor(tokens, device=device).view(1, -1), ref.to(device)
        text, bert = self.text_encoder(tokens), self.bert(tokens)
        drawn = self.diffusion.sample(bert, ref, steps, rng)
        sound = alpha * drawn[:, :STYLE] + (1 - alpha) * ref[:, :STYLE]
        s = beta * drawn[:, STYLE:] + (1 - beta) * ref[:, STYLE:]
        encoded = self.prosody.encode(self.bert_encoder(bert), s)
        d = self.prosody.durations(encoded, speed, max_pace)
        if keep is not None:
            d[keep - 1] = max(int(d[keep - 1]), 14)         # 0.35 s on the full stop: room for the word to fade out
        # stretch every phoneme to its length, then shift right by one frame, as the decoder was trained
        index = torch.repeat_interleave(torch.arange(len(d), device=device), d)
        index = torch.cat([index[:1], index[:-1]])
        pitch, energy = self.prosody.curves(encoded[:, index], s)
        samples = None if keep is None else int(d[:keep].sum()) * FRAME
        return {"text": text[:, :, index], "pitch": pitch, "energy": energy, "sound": sound}, samples

    @torch.inference_mode()
    def audio(self, m, rng):
        out = self.decoder(m["text"], m["pitch"], m["energy"], m["sound"], rng)
        return out.squeeze().float().cpu().numpy()[:-50]     # the last 2 ms carry a click


def median_pitch(pitch):
    v = pitch[pitch > VOICED_HZ]
    return float(v.median()) if v.numel() > 8 else None


def shape_melody(pitch, *, spread=1.0, lock=0.0, home=None):
    """Both on a musical (log) scale and on voiced frames only, so silence and breath stay as they are.
    lock: move the sentence's pitch centre toward `home` Hz, the voice's own centre (0 = off, 1 = all the way).
    spread: widen the melody around the sentence's centre."""
    centre = median_pitch(pitch)
    if centre is None:
        return pitch
    move = (home / centre) ** lock if home and lock else 1.0
    return torch.where(pitch > VOICED_HZ, centre * move * (pitch.clamp(min=1.0) / centre) ** spread, pitch)
