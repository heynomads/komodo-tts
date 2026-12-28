# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""komodo: small, natural text-to-speech on a normal computer.

  komodo say "Hello there."                          speak into hello-there.wav
  komodo say story.txt -v granite -o story.mp3         a text file, another voice, an MP3
  komodo say story.txt --style steady                lively (default), steady or calm
  komodo say "Wait. [pause 2s] Now." --speed 0.9     exact pauses, slower speech
  komodo voices                                      every voice, with its language and character
  komodo serve                                       an OpenAI-style speech API on http://127.0.0.1:8000
"""
import argparse
import re
import sys
import time
from pathlib import Path

from . import library as V


def _text(arg):
    if arg == "-":
        return sys.stdin.read()
    p = Path(arg).expanduser()
    kind = p.suffix.lower() if len(arg) < 1000 and "\n" not in arg else ""
    if kind in (".pdf", ".docx", ".doc", ".epub", ".html", ".htm", ".rtf", ".odt", ".srt") and (p.is_file() or " " not in arg):
        raise ValueError(f"can't read {p.name}: save its text as a .txt file first")
    if kind not in (".txt", ".md"):
        return arg
    if not p.is_file():
        raise ValueError(f"there is no file {arg}")
    raw = p.read_bytes()
    try:
        text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")               # an old Windows file
    text = text.replace("\r\n", "\n")
    if kind == ".md":
        from .text import from_markdown
        return from_markdown(text)
    return text


def _name(arg):
    p = Path(arg)
    base = p.stem if p.suffix.lower() in (".txt", ".md") else "-".join(re.findall(r"\w+", arg.lower())[:5])
    return (base or "speech") + ".wav"


def say(a):
    import soundfile as sf

    from .engine import Komodo, file_options
    text, out = _text(a.text), Path(a.out or _name(a.text)).expanduser()
    if out.suffix.lower() not in (".wav", ".mp3", ".flac", ".ogg"):
        raise ValueError(f"can't write {out.name}: use .wav, .mp3, .flac or .ogg")
    komodo = Komodo(a.voice, device=a.device)
    start, samples, file = time.perf_counter(), 0, None
    try:
        for part in komodo.stream(text, style=a.style, speed=a.speed, seed=a.seed):
            if file is None:                                        # written as it is spoken: a stopped book is not lost
                out.parent.mkdir(parents=True, exist_ok=True)
                file = sf.SoundFile(str(out), "w", komodo.sample_rate, 1, **file_options(out))
            file.write(part)
            samples += len(part)
            if sys.stderr.isatty():
                print(f"\r{samples / komodo.sample_rate:.0f} s spoken", end="", file=sys.stderr, flush=True)
    finally:
        if file is not None:
            file.close()
    if not samples:
        raise ValueError("there is nothing to read in this text")
    took, length = time.perf_counter() - start, samples / komodo.sample_rate
    print(f"\r{out}: {length:.1f} s of speech in {took:.1f} s ({length / took:.1f}x real time, {komodo.device})",
          file=sys.stderr)


def list_voices(a):
    for name, v in V.voices().items():
        print(f"{name:9} {v['language']:22} {v['description']}")


def serve(a):
    from .server import run
    run(a.voice, a.host, a.port, a.device)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="komodo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True, metavar="say | voices | serve")
    p = sub.add_parser("say", help="speak a text into an audio file")
    p.add_argument("text", help="the text, a .txt / .md file, or - to read standard input")
    p.add_argument("-v", "--voice", default=V.DEFAULT, help=f"a voice name or a voice folder (default: {V.DEFAULT})")
    p.add_argument("-o", "--out", help="output file: .wav, .mp3, .flac or .ogg")
    p.add_argument("-s", "--style", default="lively", choices=("lively", "steady", "calm"))
    p.add_argument("--speed", type=float, default=1.0, help="1.1 = 10 %% faster, 0.9 = slower")
    p.add_argument("--seed", type=int, default=0, help="another number gives another take of the same text")
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), help="picked automatically when left out")
    p.set_defaults(run=say)
    p = sub.add_parser("voices", help="list the voices")
    p.set_defaults(run=list_voices)
    p = sub.add_parser("serve", help="an OpenAI-style speech API on this computer")
    p.add_argument("-v", "--voice", default=V.DEFAULT, help="the voice to load at start")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", choices=("cuda", "mps", "cpu"))
    p.set_defaults(run=serve)
    a = ap.parse_args(argv)
    try:
        a.run(a)
    except (ValueError, ConnectionError, OSError, ImportError) as e:
        sys.exit(f"komodo: {e}")
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
