import numpy as np
import pytest
import torch

from komodo_tts import engine as E
from komodo_tts.model import KomodoModel, median_pitch, shape_melody
from tools.export_voice import fold_weight_norm


@pytest.fixture(scope="module")
def komodo():
    """The full pipeline with random weights: shapes, pauses and repeatability, not the sound."""
    torch.manual_seed(0)
    k = E.Komodo.__new__(E.Komodo)
    k.model, k.device, k.workers, k.threads = KomodoModel().eval(), "cpu", 2, 1
    torch.nn.init.constant_(k.model.prosody.duration_proj.bias, -3.0)      # short sounds, fast test
    styles = torch.randn(3, 256)
    k.voice = E.V.Voice("test", "en-us", 1.0, 1.0, 150.0, 0.2, styles, 0, [E.T.words(t) for t in ("a cat", "the sea", "go")], "")
    k._anchor = styles[0]
    return k


def test_parameter_count(komodo):
    assert round(sum(p.numel() for p in komodo.model.parameters()) / 1e6) == 107


@pytest.mark.parametrize("style", ["lively", "steady", "calm"])
def test_stream_and_say_agree_and_repeat(komodo, style):
    parts = list(komodo.stream("One. Two three.\n\nFour.", style=style))
    assert len(parts) == 3 and all(np.isfinite(p).all() and p.dtype == np.float32 for p in parts)
    assert np.array_equal(np.concatenate(parts), komodo.say("One. Two three.\n\nFour.", style=style))


def test_pauses_are_exact(komodo):
    st = E.STYLES["lively"]
    gaps = [g for _, _, g in komodo._plan("One. Two.[pause 2.5s] Three.\n\nFour. [pause]", st)]
    assert gaps == [st.opening, 2.5, st.paragraph, 0.15]
    assert [g for _, _, g in komodo._plan("[pause 1s] Hi.", st)] == [1.0, 0.15]


def test_nothing_to_say(komodo):
    assert len(komodo.say(" ... ")) == 0
    with pytest.raises(ValueError):
        komodo.say("Hi.", style="angry")
    with pytest.raises(ValueError):
        komodo.say("Hi.", speed=9)


def test_rushed_draws_are_drawn_again_never_slowed(komodo):
    import dataclasses
    line = "Two three four five six seven."
    plain, real = komodo.say(line), komodo.model.melody
    paces = []
    def spy(*a, **k):
        out = real(*a, **k)
        paces.append(out[2])
        return out
    komodo.model.melody = spy
    try:
        komodo.voice = dataclasses.replace(komodo.voice, pace=1000.0)      # far above any draw: the first one is kept
        assert np.array_equal(komodo.say(line), plain) and len(paces) == 1
        paces.clear()
        komodo.voice = dataclasses.replace(komodo.voice, pace=2.0)         # far below: every draw is tried and the
        rushed = komodo.say(line)                                          # calmest one is kept as the model made it
        assert len(paces) == E.DRAWS and len(rushed) < 1.5 * len(plain)
        assert np.array_equal(rushed, komodo.say(line))                    # still the same take every time
    finally:
        komodo.model.melody = real
        komodo.voice = dataclasses.replace(komodo.voice, pace=None)


def test_melody_shaping():
    pitch = torch.tensor([[0.0] * 5 + [100.0, 110, 120, 130, 140] * 4])
    wide = shape_melody(pitch, spread=1.25)
    assert torch.equal(wide[pitch < 30], pitch[pitch < 30])
    assert median_pitch(wide) == pytest.approx(median_pitch(pitch)) and wide.max() > pitch.max()
    moved = shape_melody(pitch, lock=1.0, home=200.0)
    assert median_pitch(moved) == pytest.approx(200.0) and torch.equal(moved[pitch < 30], pitch[pitch < 30])


def test_weight_norm_folding():
    conv = torch.nn.Sequential(torch.nn.utils.weight_norm(torch.nn.Conv1d(4, 6, 3)))
    with torch.no_grad():
        conv[0].weight_g.mul_(1.7)
    plain = torch.nn.Sequential(torch.nn.Conv1d(4, 6, 3))
    plain.load_state_dict(fold_weight_norm(conv.state_dict()))
    x = torch.randn(1, 4, 20)
    assert torch.allclose(conv(x), plain(x), atol=1e-5)


def test_trim_keeps_the_speech_and_cuts_the_silence():
    x = np.concatenate([np.full(9600, 1e-5), np.ones(24000) * 0.1, np.full(12000, 1e-5)]).astype(np.float32)
    y = E._trim(x)
    assert (y > 0.05).sum() == 24000 and abs(len(y) - 24000 * 1.17) < 480


def test_short_sentences_ride_on_a_carrier(komodo):
    ids, keep = E.T.with_carrier("Why?", E.CARRIER, "en-us")
    assert ids[:keep] == E.T.ids("wˈaɪ ?") and len(ids) > keep + 30
    assert E.T.with_carrier("Oh.", E.CARRIER, "en-us")[1] == len(E.T.ids("ˈoʊ ."))
    line = komodo._plan("Oh.", E.STYLES["lively"])[0]
    m = komodo._melody(line, 1.0, 0)
    assert 0 < m["samples"] < m["pitch"].shape[-1] * 300


def test_impossible_melodies_never_reach_the_speaker(komodo, monkeypatch):
    real = komodo.model.melody

    def misfire(*a, **k):
        m, samples, pace = real(*a, **k)
        return {**m, "pitch": m["pitch"] + 18000, "energy": m["energy"] + 850}, samples, pace

    monkeypatch.setattr(komodo.model, "melody", misfire)
    m = komodo._melody(komodo._plan("Hello over there, my friend.", E.STYLES["lively"])[0], 1.0, 0)
    assert m["pitch"].max() <= E.MAX_PITCH and m["energy"].max() <= E.MAX_ENERGY


def test_the_cut_lands_in_the_pause():
    x = np.concatenate([np.ones(5000), np.zeros(2000), np.ones(3000)]).astype(np.float32)
    assert 5000 < E._quietest(x, 3000, 9000) < 7000
