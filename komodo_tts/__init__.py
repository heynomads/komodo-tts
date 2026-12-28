# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Komodo: small, natural text-to-speech that runs on a normal computer.

    from komodo_tts import Komodo
    komodo = Komodo("willow")
    komodo.save("Hello there.", "hello.wav")
"""
from .engine import STYLES, Komodo
from .library import voices

__version__ = "0.1.0"
__all__ = ["Komodo", "STYLES", "voices", "__version__"]
