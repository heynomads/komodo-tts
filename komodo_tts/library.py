# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Where voices come from: a folder on disk, or the voice library on Hugging Face (one download per voice)."""
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors.torch import load_file

REPO = os.environ.get("KOMODO_VOICES_REPO", "heynomads/komodo-voices")
FILES = ("voice.json", "model.safetensors", "styles.safetensors")
DEFAULT = "willow"
ENGINE = "komodo-1"


@dataclass
class Voice:
    name: str
    espeak: str
    speed: float
    gain: float
    pitch: float
    sigma_data: float
    styles: torch.Tensor
    anchor: int
    words: list = field(repr=False)
    weights: str = field(repr=False)
    pace: float = None          # phonemes per second at which this voice matches its narrator (None: no pace limit)


def _hub(filename):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
    try:
        return hf_hub_download(REPO, filename)
    except LocalEntryNotFoundError:
        raise ConnectionError(f"'{filename}' is not on this computer yet and huggingface.co cannot be reached") from None
    except HfHubHTTPError as e:
        raise ConnectionError(f"could not download '{filename}' from huggingface.co/{REPO}: {e}") from None


def voices():
    """The library: {name: {"language", "accent", "description", ...}}."""
    local = os.environ.get("KOMODO_VOICES_DIR")
    path = Path(local) / "voices.json" if local else Path(_hub("voices.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def folder(name):
    """A voice name or a path to a voice folder -> the folder with its three files (downloaded when needed)."""
    if (Path(name).expanduser() / "voice.json").is_file():
        return Path(name).expanduser()
    local = os.environ.get("KOMODO_VOICES_DIR")
    if local and (Path(local) / name / "voice.json").is_file():
        return Path(local) / name
    known = voices()
    if name not in known:
        raise ValueError(f"no voice called {name!r}. Voices: {', '.join(known)} (or the path of a voice folder)")
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache(REPO, f"{name}/model.safetensors"), str):
        print(f"Downloading the voice {name}, 216 MB, only this once ...", file=sys.stderr, flush=True)
    return Path([_hub(f"{name}/{f}") for f in FILES][0]).parent      # one snapshot folder holds all three


def load(name):
    d = folder(name)
    c = json.loads((d / "voice.json").read_text(encoding="utf-8"))
    if c["engine"] != ENGINE:
        raise ValueError(f"voice {name!r} needs engine {c['engine']!r}; this version has {ENGINE!r}: update komodo-tts")
    from .text import words
    return Voice(c["name"], c["espeak"], c["speed"], 10 ** (c["gain_db"] / 20), c["pitch_hz"],
                 c["sigma_data"],
                 load_file(d / "styles.safetensors")["styles"].float(), c["anchor"], [words(t) for t in c["texts"]],
                 str(d / "model.safetensors"), c.get("pace"))
