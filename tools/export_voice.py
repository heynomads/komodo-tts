#!/usr/bin/env python3
# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Turn a trained checkpoint into a voice folder the `komodo` command can speak with.

  python tools/export_voice.py --ckpt logs/epoch_2nd_00019.pth --config config.yml --voicepack myvoice.voicepack.pt \\
      --name myvoice --out voices/myvoice [--espeak en-us] [--speed 1.0]

The voicepack is what render/komodo_session.py writes when VOICEPACK=<file> is set (the reference styles of the
training clips). Keeps only what speaking needs (about 108 M of the checkpoint's parameters), folds the weight norm in
and stores half precision: about 220 MB per voice instead of 600 MB. Every tensor is checked on the way. Then the
voice reads render/texts/long_form_en.txt once to measure its loudness (brought to -19 LUFS) and its pitch centre."""
import argparse
import json
import re
import sys
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from komodo_tts.model import KomodoModel  # noqa: E402

BERT = {
    "embeddings.word_embeddings.weight": "word.weight", "embeddings.position_embeddings.weight": "position.weight",
    "embeddings.LayerNorm.": "embed_norm.", "encoder.embedding_hidden_mapping_in.": "project.",
    "encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.": "ffn_norm.TMP",
    "encoder.albert_layer_groups.0.albert_layers.0.attention.query.": "query.",
    "encoder.albert_layer_groups.0.albert_layers.0.attention.key.": "key.",
    "encoder.albert_layer_groups.0.albert_layers.0.attention.value.": "value.",
    "encoder.albert_layer_groups.0.albert_layers.0.attention.dense.": "dense.",
    "encoder.albert_layer_groups.0.albert_layers.0.attention.LayerNorm.": "attention_norm.",
    "encoder.albert_layer_groups.0.albert_layers.0.ffn.": "ffn.",
    "encoder.albert_layer_groups.0.albert_layers.0.ffn_output.": "ffn_out.",
}
DIFFUSION = [(r"attention\.attention\.to_out", "to_out"), (r"attention\.", ""), (r"feed_forward\.0", "ff_in"),
             (r"feed_forward\.2", "ff_out"), (r"^to_out\.1", "out"), (r"to_mapping\.0", "map1"),
             (r"to_mapping\.2", "map2"), (r"to_time\.0\.0\.weights", "time_weights"), (r"to_time\.0\.1", "time"),
             (r"to_features\.0", "features")]


def fold_weight_norm(sd):
    """weight_g * weight_v / ||weight_v|| -> weight (both of PyTorch's spellings)."""
    out = {}
    for k, v in sd.items():
        for g, vv in ((".weight_g", ".weight_v"),
                      (".parametrizations.weight.original0", ".parametrizations.weight.original1")):
            if k.endswith(g):
                w = sd[k[:-len(g)] + vv]
                norm = w.flatten(1).norm(dim=1).view(-1, *[1] * (w.dim() - 1))
                out[k[:-len(g)] + ".weight"] = v * w / norm
                break
            if k.endswith(vv):
                break
        else:
            out[k] = v
    return out


def convert(net):
    out = {}
    for part, sd in net.items():
        sd = fold_weight_norm({k.replace("module.", "", 1): v.float() for k, v in sd.items()})
        if part == "bert":
            for k, v in sd.items():
                if k == "embeddings.token_type_embeddings.weight":
                    out["bert.token_type"] = v[0]
                for old, new in BERT.items():
                    if k.startswith(old):
                        out["bert." + new.replace("TMP", "") + k[len(old):]] = v
        elif part in ("bert_encoder", "text_encoder"):
            out.update({f"{part}.{k}": v for k, v in sd.items()})
        elif part == "predictor":
            for k, v in sd.items():
                k = k.replace("text_encoder.lstms.", "lstms.").replace("duration_proj.linear_layer.", "duration_proj.")
                out["prosody." + k] = v
        elif part == "diffusion":
            for k, v in sd.items():
                if k.startswith("unet.") and "fixed_embedding" not in k:      # the net is stored twice upstream
                    k = k[5:]
                    for old, new in DIFFUSION:
                        k = re.sub(old, new, k)
                    out["diffusion." + k] = v
        elif part == "decoder":
            for k, v in sd.items():
                k = k.replace("asr_res.0.", "asr_res.").replace("generator.m_source.l_linear", "generator.source.l_linear")
                out["decoder." + k] = v
    return out


def measure(folder, text, lufs=-19.0):
    """-> (gain in dB that brings the voice to `lufs`, its median pitch centre in Hz)"""
    import pyloudnorm
    from komodo_tts import STYLES, Komodo
    from komodo_tts.model import median_pitch
    k = Komodo(folder)
    lines = [x for x in k._plan(text, STYLES["lively"]) if x[0]]
    centres = [median_pitch(k._melody(x, k.voice.speed, 0)["pitch"]) for x in lines]
    loud = pyloudnorm.Meter(k.sample_rate).integrated_loudness(k.say(text))
    return round(lufs - loud, 2), round(sorted(c for c in centres if c)[len(centres) // 2], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--voicepack", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--espeak", default="en-us", help="the espeak language the voice was TRAINED with")
    ap.add_argument("--speed", type=float, default=1.0, help="the voice's normal reading speed")
    ap.add_argument("--text", help="another text for the measurement (needed for a language other than English)")
    ap.add_argument("--float32", action="store_true")
    a = ap.parse_args()

    sigma = float(yaml.safe_load(open(a.config))["model_params"]["diffusion"]["dist"]["sigma_data"])
    sd = convert(torch.load(a.ckpt, map_location="cpu", weights_only=True)["net"])
    model = KomodoModel(sigma)
    model.load_state_dict(sd, strict=True)            # every tensor present, right shape, none left over
    pack = torch.load(a.voicepack, map_location="cpu", weights_only=True)
    names = sorted(pack["texts"])
    if pack["anchor"] not in names:
        raise SystemExit(f"the anchor {pack['anchor']} is not in the voicepack")
    dtype = torch.float32 if a.float32 else torch.float16
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.to(dtype).contiguous() for k, v in sd.items()}, out / "model.safetensors")
    save_file({"styles": torch.cat([pack["styles"][n] for n in names]).to(dtype)}, out / "styles.safetensors")
    card = {"name": a.name, "engine": "komodo-1", "espeak": a.espeak, "speed": a.speed, "gain_db": 0.0, "pitch_hz": 0.0,
            "sigma_data": sigma, "anchor": names.index(pack["anchor"]), "texts": [pack["texts"][n] for n in names]}
    write = lambda: (out / "voice.json").write_text(json.dumps(card, ensure_ascii=False), encoding="utf-8")
    write()
    text = Path(a.text) if a.text else Path(__file__).resolve().parents[1] / "render" / "texts" / "long_form_en.txt"
    card["gain_db"], card["pitch_hz"] = measure(str(out), text.read_text(encoding="utf-8"))
    write()
    n = sum(p.numel() for p in model.parameters())
    mb = sum(f.stat().st_size for f in out.iterdir()) / 1e6
    print(f"{a.name}: {n / 1e6:.1f} M parameters, {len(names)} reference styles, {mb:.0f} MB in {out}; "
          f"gain {card['gain_db']:+.1f} dB, pitch centre {card['pitch_hz']:.0f} Hz")


if __name__ == "__main__":
    main()
