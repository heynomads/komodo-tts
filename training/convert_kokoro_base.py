#!/usr/bin/env python3
"""KOKORO TRACK. Convert the published Kokoro-82M weights into a StyleTTS2-format warm start.

kokoro-v1_0.pth stores {module: state_dict} for the five inference modules
(bert, bert_encoder, predictor, text_encoder, decoder), with a DataParallel
`module.` prefix on every key. The StyleTTS2/kikiri trainer wants
{"net": {module: state_dict}} with bare keys. Everything else the trainer
needs (style encoders, diffusion, discriminators) is initialised fresh and
trained in stages 1 and 2.

Usage:
    python training/convert_kokoro_base.py --out /data/myvoice/kokoro_base.pth
        [--weights /path/to/kokoro-v1_0.pth]   # default: download hexgrad/Kokoro-82M

Output is ~300 MB; it is the `pretrained_model` in configs/komodo_melody.yml.
"""
import argparse
import os

import torch

MODULES = ["bert", "bert_encoder", "predictor", "text_encoder", "decoder"]


def strip_prefix(sd):
    return {k.replace("module.", "", 1) if k.startswith("module.") else k: v
            for k, v in sd.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="",
                    help="local kokoro-v1_0.pth (default: fetch from the Hub)")
    a = ap.parse_args()

    path = a.weights
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id="hexgrad/Kokoro-82M", filename="kokoro-v1_0.pth")
    raw = torch.load(path, map_location="cpu", weights_only=False)
    missing = [m for m in MODULES if m not in raw]
    assert not missing, f"not a Kokoro-82M checkpoint, missing {missing}"
    net = {m: strip_prefix(raw[m]) for m in MODULES}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"net": net}, a.out)
    n = sum(len(v) for v in net.values())
    print(f"KOKORO_BASE_SAVED {a.out} ({n} tensors over {len(net)} modules)")


if __name__ == "__main__":
    main()
