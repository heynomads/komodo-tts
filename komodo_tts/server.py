# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""POST /v1/audio/speech, the request shape OpenAI clients already send. Needs `pip install "komodo-tts[serve]"`.

  {"input": "Hello.", "voice": "willow", "response_format": "mp3", "speed": 1.0, "style": "lively", "stream": false}

With "stream": true (or "response_format": "pcm") the audio is sent sentence by sentence as 24 kHz 16-bit mono PCM."""
import io
import itertools
import threading

# the voice names OpenAI clients send by default -> the nearest of ours, so an app works before anyone changes its settings
OPENAI_VOICES = {"alloy": "willow", "nova": "willow", "shimmer": "willow", "coral": "heron", "sage": "heron", "marin": "heron",
                 "fable": "granite", "onyx": "granite", "cedar": "granite", "ash": "basalt", "ballad": "basalt",
                 "echo": "basalt", "verse": "basalt"}


def build(default_voice, device=None):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import Response, StreamingResponse
    from pydantic import BaseModel, Field

    from . import library as V
    from .engine import STYLES, Komodo, file_options

    app, loaded, lock = FastAPI(title="Komodo"), {}, threading.Lock()
    media = {"mp3": "audio/mpeg", "wav": "audio/wav", "flac": "audio/flac", "ogg": "audio/ogg", "opus": "audio/ogg", "pcm": "audio/L16;rate=24000"}

    class Speech(BaseModel):
        input: str = Field(min_length=1, max_length=200_000)
        voice: str = default_voice
        model: str = "komodo"
        response_format: str = "mp3"
        speed: float = Field(1.0, ge=0.25, le=4.0)           # OpenAI's range; the voices manage 0.5 to 2
        style: str = "lively"
        seed: int = 0
        stream: bool = False

    def komodo(name):
        with lock:
            if name in OPENAI_VOICES and name not in loaded and name not in V.voices():
                name = OPENAI_VOICES[name]
            if name not in loaded:
                if name != default_voice and name not in V.voices():      # names only: a request can't open folders
                    raise HTTPException(404, f"no voice called {name!r}")
                loaded[name] = Komodo(name, device=device)
            return loaded[name]

    komodo(default_voice)

    @app.get("/v1/voices")
    def list_voices():
        return V.voices()

    @app.get("/v1/models")
    def list_models():
        return {"object": "list", "data": [{"id": "komodo", "object": "model", "owned_by": "komodo-tts"}]}

    @app.post("/v1/audio/speech")
    def speech(r: Speech):
        import numpy as np
        import soundfile as sf
        if r.response_format not in media:
            raise HTTPException(400, f"response_format must be one of {', '.join(media)}")
        if r.style not in STYLES:
            raise HTTPException(400, f"style must be one of {', '.join(STYLES)}")
        k, speed = komodo(r.voice), min(2.0, max(0.5, r.speed))

        try:
            if r.stream or r.response_format == "pcm":
                turn = k.stream(r.input, style=r.style, speed=speed, seed=r.seed)
                first = next(turn, None)                    # a mistake in the text shows up here, before the answer starts
                parts = itertools.chain([] if first is None else [first], turn)
                return StreamingResponse(((p * 32767).astype("<i2").tobytes() for p in parts), media_type=media["pcm"])
            audio = k.say(r.input, style=r.style, speed=speed, seed=r.seed)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        if not len(audio):
            raise HTTPException(400, "there is nothing to read in this text")
        buf = io.BytesIO()
        kind = {"format": "OGG", "subtype": "OPUS"} if r.response_format == "opus" else {"format": r.response_format.upper()}
        kind.update(file_options(r.response_format))
        sf.write(buf, np.asarray(audio), k.sample_rate, **kind)
        return Response(buf.getvalue(), media_type=media[r.response_format])

    return app


def run(voice, host, port, device):
    try:
        import uvicorn
        app = build(voice, device)
    except ModuleNotFoundError as e:
        raise ImportError(f'{e.name} is missing: pip install "komodo-tts[serve]"') from None
    uvicorn.run(app, host=host, port=port)
