# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Komodo("willow").save("Hello.", "hello.wav"): sentence by sentence, melody first, then sound.

The reading styles are the renderer settings the voices were tuned and approved with (docs/MELODY.md):
  lively   each sentence keeps its own pitch centre and the melody is widened a little (the default)
  steady   every sentence on the voice's own pitch centre: audiobooks, long explainers
  calm     steady, with long pauses: meditations, sleep stories
"""
import hashlib
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import torch
from safetensors.torch import load_file

from . import text as T
from . import library as V
from .model import SAMPLE_RATE, KomodoModel, shape_melody


@dataclass(frozen=True)
class Style:
    lock: float                 # how firmly sentences keep to the voice's own pitch centre (0 = free)
    spread: float               # melody range, 1 = as trained
    sentence: float             # seconds of silence after a sentence
    paragraph: float
    opening: float              # after the very first sentence
    cue: float                  # after "breathe in" and similar, and for a bare [pause]
    breath: bool = False        # does a sentence about breathing get the long pause?


STYLES = {
    "lively": Style(0.0, 1.25, 0.5, 1.0, 0.5, 1.2),
    "steady": Style(1.0, 1.0, 0.75, 1.5, 0.75, 1.5),
    "calm": Style(1.0, 1.0, 2.7, 4.7, 3.7, 6.7, breath=True),
}
CLAUSE_GAP = 0.2                # where one long sentence had to be cut at a comma
SHORT = 15                      # phonemes: anything shorter ("Yes.") is outside what the voices learned from ...
CARRIER = "She walked home with the others."          # ... so it is spoken with this behind it, which is cut off again.
                                # Not a hard consonant first: before "Two people ..." the voices said "goat" for "go"
MAX_PITCH, MAX_ENERGY = 600.0, 14.0     # 246 ordinary sentences in six voices stayed below 350 Hz and 9.6
PACE_LIMIT = 1.15               # a draw planned more than 15 % faster than the voice's narrator usually reads is drawn
                                # again; nothing is slowed down. Some draws ran 20-26 % faster (willow: 23 % of 60 takes
                                # over 1.15) and Marvin heard one as "sped up"; faster readings up to 1.15 are natural
                                # (the narrators themselves vary more than that) and stay as they are (29 Dec 2026)
DRAWS = 4                       # in 360 takes no sentence had more than 4 of 5 draws over the limit


def file_options(name):
    """Extra settings for writing a file of this kind: MP3 and Ogg at their best quality. The default MP3 is about
    54 kbit/s, which adds audible hiss and warble to a voice; this gives about 85 kbit/s (variable, like LAME -V0)."""
    kind = str(name).lower().rsplit(".", 1)[-1]
    return {"compression_level": 0.0} if kind in ("mp3", "ogg", "opus") else {}


def pick_device(device=None):
    device = device or os.environ.get("KOMODO_DEVICE")
    if device:
        there = {"cuda": torch.cuda.is_available, "mps": torch.backends.mps.is_available}.get(device.split(":")[0], lambda: True)
        if not there():
            raise ValueError(f"this computer has no {device!r} device; leave it out and the best one is picked")
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available() and tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 9):
        return "mps"
    return "cpu"


class Komodo:
    """One voice, loaded and ready.

    voice   a library name (`komodo voices`) or the path of a voice folder
    device  "cuda", "mps" (Apple chips) or "cpu"; picked for you when left out
    """

    sample_rate = SAMPLE_RATE

    def __init__(self, voice=V.DEFAULT, device=None, workers=None):
        self.voice = V.load(voice)
        self.device = pick_device(device)
        self.model = KomodoModel(self.voice.sigma_data)
        self.model.load_state_dict({k: v.float() for k, v in load_file(self.voice.weights).items()}, strict=True)
        self.model.eval().requires_grad_(False)
        # The melody network is many tiny steps, which a processor does faster than an Apple graphics chip; the sound
        # network is a few huge ones. So on a Mac they run side by side, each where it is quick.
        self.model.to(self.device if self.device != "mps" else "cpu")
        self.model.decoder.to(self.device)
        cores = os.cpu_count() or 2
        self.workers = workers or (1 if self.device == "cuda" else 3 if self.device == "mps" else max(1, min(4, cores // 2)))
        self.threads = max(1, min(2, cores // self.workers))
        self._anchor = self.voice.styles[self.voice.anchor]

    # ------------------------------------------------------------ public

    def say(self, text, *, style="lively", speed=1.0, seed=0, **overrides):
        """The whole text as one float32 array, 24 kHz mono, about -19 LUFS (as loud as -16 LUFS in stereo)."""
        parts = list(self.stream(text, style=style, speed=speed, seed=seed, **overrides))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    def save(self, text, path, **kwargs):
        """Speak into a file: .wav, .mp3, .flac or .ogg. Returns its length in seconds."""
        import soundfile as sf
        audio = self.say(text, **kwargs)
        if not len(audio):
            raise ValueError("there is nothing to read in this text")
        sf.write(str(path), audio, SAMPLE_RATE, **file_options(path))
        return len(audio) / SAMPLE_RATE

    def stream(self, text, *, style="lively", speed=1.0, seed=0, **overrides):
        """Yields audio as soon as each sentence is ready (its pause included). `overrides` changes single settings of
        the reading style: lock, spread, sentence, paragraph, opening, cue. The same text and seed give the same take."""
        if style not in STYLES:
            raise ValueError(f"no reading style {style!r}; choose one of {', '.join(STYLES)}")
        if not 0.5 <= speed <= 2:
            raise ValueError("speed must be between 0.5 and 2")
        st = replace(STYLES[style], **overrides)
        lines = self._plan(text, st)
        melody = lambda line: self._melody(line, speed * self.voice.speed, seed)
        in_pool = self.device == "cpu"                            # a graphics chip does the sound of one sentence at a time
        job = (lambda line: self._sound(melody(line), st)) if in_pool else melody
        ahead = 1 if in_pool else self.workers * 2                # on a processor the first sentence gets it all
        with ThreadPoolExecutor(self.workers, initializer=torch.set_num_threads, initargs=(self.threads,)) as pool:
            waiting, todo = deque(), deque(lines)
            try:
                while waiting or todo:
                    while todo and len(waiting) < ahead:
                        line = todo.popleft()
                        waiting.append((line, pool.submit(job, line) if line[0] else None))
                    (words, _, gap), future = waiting.popleft()
                    audio = np.zeros(0, dtype=np.float32)
                    if future is not None:
                        audio = future.result() if in_pool else self._sound(future.result(), st)
                    yield np.concatenate([audio, np.zeros(int(gap * SAMPLE_RATE), dtype=np.float32)])
                    ahead = self.workers * 2
            finally:
                for _, future in waiting:
                    if future is not None:
                        future.cancel()

    # ------------------------------------------------------------ inside

    def _plan(self, text, st):
        """-> [(sentence or None, phoneme ids, silence after it in seconds)]"""
        lines = []
        for kind, value in T.split(text, english=self.voice.espeak.startswith("en"), day_first=self.voice.espeak != "en-us"):
            if kind == "say":
                breath = st.breath and T.words(value) & {"breathe", "breath", "inhale", "exhale"}
                gap = st.opening if not lines else st.cue if breath else st.sentence
                pieces = T.clauses(value, self.voice.espeak)
                lines += [(p, i, CLAUSE_GAP) for p, i in pieces[:-1]] + [(*pieces[-1], gap)]
            elif kind == "paragraph":
                if lines:
                    lines[-1] = (*lines[-1][:2], max(lines[-1][2], st.paragraph))
            else:
                seconds = st.cue if value is None else value
                if lines and lines[-1][0]:
                    lines[-1] = (*lines[-1][:2], seconds)
                else:
                    lines.append((None, None, seconds))
        if lines and lines[-1][0]:
            lines[-1] = (*lines[-1][:2], 0.15)
        return lines

    def _reference(self, sentence):
        """Half the training clip whose words are closest to this sentence, half the voice's longest clip."""
        w = T.words(sentence)
        best = max(range(len(self.voice.words)),
                   key=lambda i: len(w & self.voice.words[i]) / (len(w | self.voice.words[i]) + 1e-9))
        return (0.5 * self.voice.styles[best] + 0.5 * self._anchor).unsqueeze(0)

    def _melody(self, line, speed, seed):
        sentence, ids, _ = line
        keep, ref = None, self._reference(sentence)
        # voice.pace was measured with the voice's own speed in it: only the reader's --speed moves the limit
        limit = self.voice.pace * speed / self.voice.speed * PACE_LIMIT if self.voice.pace else None
        if len(ids) < SHORT:
            ids, keep = T.with_carrier(sentence, CARRIER, self.voice.espeak)
        draws = []
        for retry in range(DRAWS):
            # a melody no human voice could have, or a reading far more rushed than the narrator's, is a misfire:
            # draw another one (the first draw that is neither is kept as the model made it)
            rng = torch.Generator().manual_seed(int(hashlib.md5(sentence.encode()).hexdigest()[:8], 16) + seed + 7919 * retry)
            m, samples, pace = self.model.melody(ids, ref, rng, keep=keep, speed=speed)
            wild = bool(m["pitch"].max() > MAX_PITCH or m["energy"].max() > MAX_ENERGY)
            draws.append((wild, pace, retry, m, samples, rng))
            if not wild and (limit is None or pace <= limit):
                break
        # the good draw if there is one; otherwise the sane one with the calmest pace
        _, _, _, m, samples, rng = min(draws, key=lambda t: (t[0], t[1] if limit and t[1] > limit else 0.0, t[2]))
        m["pitch"], m["energy"] = m["pitch"].clamp(max=MAX_PITCH), m["energy"].clamp(max=MAX_ENERGY)
        return {**m, "rng": rng, "samples": samples}

    def _sound(self, m, st):
        rng, samples = m.pop("rng"), m.pop("samples")
        m["pitch"] = shape_melody(m["pitch"], spread=st.spread, lock=st.lock, home=self.voice.pitch)
        x = self.model.audio({k: v.to(self.device) for k, v in m.items()}, rng) * self.voice.gain
        x = _trim(x if samples is None else x[:_quietest(x, samples - int(0.35 * SAMPLE_RATE), samples)])
        fade_in, fade_out = min(int(0.005 * SAMPLE_RATE), len(x) // 4), min(int(0.1 * SAMPLE_RATE), len(x) // 3)
        x[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)
        x[len(x) - fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32)
        return _limit(x)


def _trim(x, floor_db=-45.0, before=0.05, after=0.12):
    """Cuts the silence every sentence carries at both ends (0.7 s together, learned from the training clips), so that
    a pause lasts exactly as long as the reading style, or a [pause] tag, says."""
    hop = SAMPLE_RATE // 100
    n = len(x) // hop
    if n < 10:
        return x
    level = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1))
    loud = np.flatnonzero(level > level.max() * 10 ** (floor_db / 20))
    return x[max(0, int(loud[0] * hop - before * SAMPLE_RATE)):int((loud[-1] + 1) * hop + after * SAMPLE_RATE)].copy()


def _quietest(x, start, end, window=480):
    """The middle of the quietest 20 ms between two points: where a short sentence is cut from its carrier."""
    power = np.convolve(x[max(0, start):end] ** 2, np.ones(window) / window, "valid")
    return max(0, start) + int(power.argmin()) + window // 2


def _limit(x, knee=0.8, ceiling=0.98):
    """Leaves everything below the knee untouched and rounds off the rare louder peaks."""
    over = np.abs(x) > knee
    if over.any():
        room = ceiling - knee
        x[over] = np.sign(x[over]) * (knee + room * np.tanh((np.abs(x[over]) - knee) / room))
    return x
