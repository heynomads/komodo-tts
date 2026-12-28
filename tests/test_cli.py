"""The command and the server, used the way a person uses them (no voice download, no network)."""
import json
import subprocess
import sys

import numpy as np
import pytest


@pytest.fixture
def shelf(tmp_path, monkeypatch):
    (tmp_path / "voices.json").write_text(json.dumps({"willow": {"language": "English (British)", "description": "Test."}}))
    monkeypatch.setenv("KOMODO_VOICES_DIR", str(tmp_path))
    return tmp_path


def komodo(*args, stdin=None):
    return subprocess.run([sys.executable, "-m", "komodo_tts.cli", *args], capture_output=True, text=True, input=stdin)


def test_help_and_voices(shelf):
    assert "say" in komodo("--help").stdout and "--style" in komodo("say", "--help").stdout
    out = komodo("voices")
    assert out.returncode == 0 and "willow" in out.stdout and "British" in out.stdout


@pytest.mark.parametrize("args,says", [
    (("say", "Hi.", "-v", "nobody"), "no voice called 'nobody'"),
    (("say", "Hi.", "-o", "x.docx"), "can't write x.docx"),
    (("say", "missing.txt"), "there is no file missing.txt"),
    (("say", "story.pdf"), "can't read story.pdf"),
])
def test_mistakes_get_a_plain_answer(shelf, args, says):
    out = komodo(*args)
    assert out.returncode == 1 and says in out.stderr and "Traceback" not in out.stderr


def test_server(shelf, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from komodo_tts import engine, server

    class Fake:
        sample_rate = 24000

        def __init__(self, voice, device=None):
            pass

        def stream(self, text, **k):
            yield np.full(2400, 0.1, dtype=np.float32)

        def say(self, text, **k):
            return np.full(2400, 0.1, dtype=np.float32)

    monkeypatch.setattr(engine, "Komodo", Fake)
    c = TestClient(server.build("willow"))
    assert "willow" in c.get("/v1/voices").json()
    ask = {"input": "Hello.", "voice": "willow", "model": "tts-1"}
    assert c.post("/v1/audio/speech", json={**ask, "response_format": "wav"}).content[:4] == b"RIFF"
    assert len(c.post("/v1/audio/speech", json={**ask, "response_format": "pcm"}).content) == 4800
    assert c.post("/v1/audio/speech", json=ask).headers["content-type"] == "audio/mpeg"
    assert c.post("/v1/audio/speech", json={**ask, "voice": "../../etc"}).status_code == 404
    assert c.post("/v1/audio/speech", json={**ask, "voice": "alloy", "speed": 4.0}).status_code == 200      # OpenAI's defaults
    assert c.post("/v1/audio/speech", json={**ask, "response_format": "opus"}).content[:4] == b"OggS"
    assert c.get("/v1/models").json()["data"][0]["id"] == "komodo"


def test_mp3_and_ogg_are_written_at_full_quality():
    from komodo_tts.engine import file_options
    assert file_options("book.MP3") == file_options("x.ogg") == {"compression_level": 0.0}
    assert file_options("book.wav") == file_options("book.flac") == {}
