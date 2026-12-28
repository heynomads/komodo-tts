"""Small shared helpers for the vocoder-head scripts.

Three checkpoint dialects meet in this pipeline, and each mismatch fails
SILENTLY with strict=False — so every loader here converts names explicitly
and the callers assert what loaded:

  1. DataParallel prefixes: stage-2 checkpoints store `module.<key>`.
  2. Weight norm: kikiri (StyleTTS2 fork) uses the NEW parametrizations API
     (`parametrizations.weight.original0/1`); the pip `kokoro` package uses
     the OLD one (`weight_g` / `weight_v`).
  3. Spectral norm (style encoders): NEW `parametrizations.weight.original`
     + `.0._u` / `.0._v` vs OLD `weight_orig` / `weight_u` / `weight_v`.
     `weight_v` exists in BOTH old norms, so convert per norm type, never by
     blind renaming.
"""
import importlib.util
import os
import sys
import types


def strip(sd):
    """Drop a leading DataParallel `module.` from every key."""
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def new_wn_to_old(sd):
    """parametrizations weight-norm keys -> weight_g / weight_v (pip kokoro)."""
    return {k.replace("parametrizations.weight.original0", "weight_g")
             .replace("parametrizations.weight.original1", "weight_v"): v for k, v in sd.items()}


def new_sn_to_old(sd):
    """parametrizations spectral-norm keys -> weight_orig / weight_u / weight_v."""
    out = {}
    for k, v in sd.items():
        if k.endswith("parametrizations.weight.original"):
            b = k[: -len("parametrizations.weight.original")]
            out[b + "weight_orig"] = v
            out[b + "weight"] = v
        elif k.endswith("parametrizations.weight.0._u"):
            out[k[: -len("parametrizations.weight.0._u")] + "weight_u"] = v
        elif k.endswith("parametrizations.weight.0._v"):
            out[k[: -len("parametrizations.weight.0._v")] + "weight_v"] = v
        else:
            out[k] = v
    return out


def load_style_encoder_sd(module, sd):
    """Load a style-encoder state dict whichever spectral-norm dialect it is in."""
    try:
        module.load_state_dict(sd, strict=True)
    except RuntimeError:
        module.load_state_dict(new_sn_to_old(sd), strict=True)


def load_kokoro_module(km, name, sd):
    """Load one KModel module from a kikiri checkpoint, VERIFIED.
    Tolerated gaps: identity-affine InstanceNorm weights/biases only."""
    missing, unexpected = getattr(km, name).load_state_dict(new_wn_to_old(strip(sd)), strict=False)
    bad = [k for k in missing if not (k.endswith("norm.weight") or k.endswith("norm.bias"))]
    assert not bad, f"{name}: missing non-affine keys {bad[:5]}"
    assert not unexpected, f"{name}: unexpected keys {list(unexpected)[:5]}"


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


def import_styletts2_models(kikiri_dir, stub_utils=False):
    """Import kikiri's StyleTTS2 `models.py` for StyleEncoder (and optionally the
    aligner/pitch nets) without pulling in diffusion/discriminator code paths.
    Returns the imported module."""
    st2 = os.path.join(kikiri_dir, "StyleTTS2")
    if st2 not in sys.path:
        sys.path.insert(0, st2)
    names = ["Modules", "Modules.diffusion", "Modules.diffusion.sampler",
             "Modules.diffusion.modules", "Modules.diffusion.diffusion",
             "Modules.discriminators", "Modules.hifigan", "Modules.istftnet", "Modules.slmadv"]
    if stub_utils:
        names += ["Utils", "Utils.ASR", "Utils.ASR.models", "Utils.JDC", "Utils.JDC.model"]
    for n in names:
        sys.modules.setdefault(n, _Stub(n))
    spec = importlib.util.spec_from_file_location("models", os.path.join(st2, "models.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["models"] = mod
    spec.loader.exec_module(mod)
    return mod
