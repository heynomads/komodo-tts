#!/usr/bin/env python3
"""Export a Komodo voice's audio decoder (the official StyleTTS2 HiFi-GAN decoder) to ONNX (4 Dec 2026).

One sentence per call (batch 1), any length. The melody stage stays in PyTorch; komodo_session.py uses the ONNX
decoder with DECODER_ONNX=<file> (ONNX_COMPARE=1 measures how far its audio is from the PyTorch decoder).
Weight norm is baked into the weights first (same values, computed once).

usage: CKPT=<epoch_2nd_000NN.pth> CFG=<config.yml> ST2DIR=<StyleTTS2 checkout> python export_decoder_onnx.py <out.onnx>
"""
import os, sys, time
import numpy as np, torch, yaml

out_path = os.path.abspath(sys.argv[1])
ST2 = os.path.expanduser(os.environ.get("ST2DIR", "~/st2")); os.chdir(ST2); sys.path.insert(0, ST2)
_o = torch.load; torch.load = lambda *a, **k: _o(*a, **{**k, "weights_only": False})
from models import build_model, load_ASR_models, load_F0_models
from utils import recursive_munch
from Utils.PLBERT.util import load_plbert

def convert(sd):
    out = {}
    for k, v in sd.items():
        if k.endswith(".weight_g"):   out[k[:-9] + ".parametrizations.weight.original0"] = v
        elif k.endswith(".weight_v"): out[k[:-9] + ".parametrizations.weight.original1"] = v
        else: out[k] = v
    return out

config = yaml.safe_load(open(os.environ["CFG"]))
model = build_model(recursive_munch(config["model_params"]), load_ASR_models(config["ASR_path"], config["ASR_config"]),
                    load_F0_models(config["F0_path"]), load_plbert(config["PLBERT_dir"]))
params = torch.load(os.environ["CKPT"], map_location="cpu")["net"]
own = model.decoder.state_dict()
for sd in (params["decoder"], convert(params["decoder"])):
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    m = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    if len(m) >= 0.9 * len(own): break
assert len(m) >= 0.9 * len(own), f"decoder: PHANTOM {len(m)}/{len(own)}"
model.decoder.load_state_dict(m, strict=False)
dec = model.decoder.eval()
nb = 0
from torch.nn.utils import parametrize
for mod in dec.modules():
    if parametrize.is_parametrized(mod, "weight"):
        parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True); nb += 1
    elif hasattr(mod, "weight_g"):
        torch.nn.utils.remove_weight_norm(mod); nb += 1
print(f"[export] decoder loaded ({len(m)}/{len(own)} tensors), weight norm baked in {nb} layers", flush=True)

C = dec.encode.conv1.in_channels - 2 if hasattr(dec.encode, "conv1") else 512
T = 160
asr = torch.randn(1, 512, T); F0 = torch.full((1, 2 * T), 180.0); N = torch.randn(1, 2 * T) * 0.1; ref = torch.randn(1, 128)
t0 = time.time()
with torch.no_grad():
    torch.onnx.export(dec, (asr, F0, N, ref), out_path, input_names=["asr", "F0", "N", "ref"], output_names=["audio"],
                      dynamic_axes={"asr": {2: "T"}, "F0": {1: "T2"}, "N": {1: "T2"}, "audio": {2: "S"}},
                      opset_version=17, do_constant_folding=True)
print(f"[export] {out_path}: {os.path.getsize(out_path) / 1e6:.1f} MB in {time.time() - t0:.0f}s", flush=True)

import onnxruntime as ort
sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
for T2 in (97, 311):
    a = np.random.randn(1, 512, T2).astype(np.float32); f = np.full((1, 2 * T2), 200.0, np.float32)
    n = (np.random.randn(1, 2 * T2) * 0.1).astype(np.float32); r = np.random.randn(1, 128).astype(np.float32)
    y = sess.run(None, {"asr": a, "F0": f, "N": n, "ref": r})[0]
    with torch.no_grad():
        yt = dec(torch.from_numpy(a), torch.from_numpy(f), torch.from_numpy(n), torch.from_numpy(r)).numpy()
    print(f"[check] T={T2}: onnx {y.shape} torch {yt.shape} | rms onnx {np.sqrt((y ** 2).mean()):.4f} torch "
          f"{np.sqrt((yt ** 2).mean()):.4f} (the decoder adds its own random noise, so values differ slightly)", flush=True)
print("EXPORT_OK", flush=True)
