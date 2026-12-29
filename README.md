# Komodo

**Small text-to-speech that reads like an audiobook narrator, on the computer you already have.**

107 million parameters. 216 MB per voice. An hour of speech in about 3 minutes on a MacBook, and it also runs without a
graphics chip. Nothing leaves your computer. Open weights, commercial use allowed ([terms](#licence-and-credits)).

```bash
pip install komodo-tts
komodo say "Hello there."                          # writes hello-there.wav
komodo say story.txt -v granite -o story.mp3       # a whole text, another voice, an MP3
```

**Listen first:** [all six voices](https://huggingface.co/heynomads/komodo-voices), and the same sentences read by the
real narrator, by Komodo and by Kokoro.

## Why Komodo

- **It paces like someone reading to you.** The voices learned from audiobook readers, and they take their time.
- **It stays even over long texts.** `--style steady` holds one voice pitch for a whole book, `--style calm` adds the long
  silences of a meditation, and `[pause 2s]` means exactly two seconds.
- **You can make your own voice, and it can sound better than these six.** They learned from volunteers reading at
  home; clean studio-quality recordings give a clearer voice. The [step-by-step guide](https://github.com/heynomads/komodo-tts/blob/main/docs/CLONE_A_VOICE.md)
  and the [full recipe](https://github.com/heynomads/komodo-tts/blob/main/docs/TRAINING.md) are here, with [everything that failed](https://github.com/heynomads/komodo-tts/blob/main/docs/FINDINGS.md) on the way.

Need many languages, or the smallest download? Look at Kokoro, KittenTTS or Phonon. They are good, and
[we measured them too](#how-fast-how-big).

## Voices

Each voice is its own small network, trained on one real audiobook reader. **The recordings are public:** volunteers
reading public-domain books at home for LibriVox, collected by NVIDIA as Hi-Fi TTS (CC BY 4.0). A little of their rooms
is in the voices. **Trained on clean, studio-quality recordings of your own voice, Komodo sounds clearer:** in our ten
trainings, every voice whose recordings had little background noise (more than 47 dB below the voice) came out clean,
and every one with noisier recordings (under 44 dB) buzzed slightly. [How to record and train](https://github.com/heynomads/komodo-tts/blob/main/docs/CLONE_A_VOICE.md).
A voice downloads by itself the first time you use it.

| | | |
|---|---|---|
| **willow** (default) | woman, British | clear and lively |
| **heron** | woman, British | a little lower and slower |
| **granite** | man, British | deep |
| **basalt** | man, British | mid-range |
| **timber** | man, American | mid-range, the slowest reader |
| **maple** | woman, American | low |

## Three ways to read

```bash
komodo say story.txt                         # lively: the melody moves freely (default)
komodo say chapter.txt --style steady        # steady: an even voice for hours of audiobook
komodo say sleep.txt --style calm            # calm: long pauses, for meditations and bedtime stories
komodo say "Wait. [pause 2s] Now."           # an exact pause, anywhere
```

It reads `.txt` and `.md` files. Prices, dates, times, units, phone numbers, web addresses and "Henry VIII" are read the way
people say them. On the same computer, the same text always gives the same audio; `--seed 1` gives another take. A
reading that comes out much faster than the voice's narrator usually speaks is drawn again, never slowed down;
`--speed 1.2` makes it quicker, `--speed 0.8` slower.

## In your code

```python
from komodo_tts import Komodo

komodo = Komodo("willow")
komodo.save("The storm had passed by morning.", "storm.wav")

for part in komodo.stream("One sentence. Then the next one."):      # audio as soon as each sentence is ready
    print(len(part) / 24000, "seconds")                             # part: float32 samples, 24 kHz, mono
```

Or as a local server that speaks OpenAI's format. An app made for OpenAI's voices only needs the new address; its voice
names (`alloy`, `nova` ...) are matched to the nearest Komodo voice:

```bash
pip install "komodo-tts[serve]"
komodo serve                                 # http://127.0.0.1:8000/v1/audio/speech
```

## How fast, how big

One MacBook Pro (M4 Pro), 27 Dec 2026, the same texts for every model. We ran them all ourselves:

| model | parameters | licence | speed on this Mac |
|---|---|---|---|
| Phonon 31M | 31M | Apache-2.0 | 49x real time |
| Kokoro | 82M | Apache-2.0 | 21x (15x without the graphics chip) |
| **Komodo** | **107M** | Apache-2.0 code, [open voices](https://github.com/heynomads/komodo-tts/blob/main/WEIGHTS.md) | **20x** (8x without the graphics chip) |
| Pocket TTS | 100M | CC BY 4.0 | 12x |
| KittenTTS 2 Mini | 82M | Apache-2.0 | 7x |
| Supertonic 3 | 99M | OpenRAIL | 7x |

Pocket TTS, KittenTTS and Supertonic ran on the processor, as their packages do by default, so compare them with Komodo's
8x. The first sound comes after about 0.3 s (0.8 s without the graphics chip).

**Does it sound better than the others?** We can't show that, so we don't claim it. The usual automatic score (UTMOS) puts
Komodo below most of them. But that score also prefers machines to people: we had 72 sentences read by real narrators and
by each model, and it put Kokoro, KittenTTS and Supertonic above the real person 72 times out of 72. All numbers are in
[docs/BENCHMARK.md](https://github.com/heynomads/komodo-tts/blob/main/docs/BENCHMARK.md). Listen, and decide for yourself.

## What it can't do

- **English only** for now.
- **No voice cloning from a short clip.** A new voice is a training run: 1-3 hours of clean recordings, one rented GPU,
  about $12 in our test. The whole recipe is here: [docs/TRAINING.md](https://github.com/heynomads/komodo-tts/blob/main/docs/TRAINING.md).
- **No acting on command.** There is no "sad" or "angry" switch. These are narrators, and they narrate.
- **24 kHz sound**, so nothing above 12 kHz. Long, stressed words can have a slight mechanical edge.
- **Single words** on their own ("Hi.", "Stop.") are its weakest spot.
- **Needs Python 3.10+ and about 800 MB** for the program itself, nearly all of it PyTorch. On Linux, first run
  `pip install torch --index-url https://download.pytorch.org/whl/cpu`, or you get the much bigger NVIDIA version.
- **Tested on a Mac with an Apple chip.** The automatic tests also pass on Linux and Windows. NVIDIA cards should work, but
  we haven't tried one yet. Macs with an Intel chip can't install it: PyTorch no longer supports them.

Want to clone any voice from a 10-second clip, or need 31 languages? That is our bigger model,
[Twelve](https://github.com/heynomads/twelve-tts), which needs an NVIDIA GPU.

## Licence and credits

- **This code:** Apache-2.0.
- **The voices** are fine-tuned from [StyleTTS 2](https://github.com/yl4579/StyleTTS2) by Yinghao Aaron Li et al. (MIT
  code; the pre-trained weights have [their own terms](https://github.com/yl4579/StyleTTS2#license)), on
  [Hi-Fi TTS](https://openslr.org/109) by NVIDIA (CC BY 4.0, made from public-domain LibriVox recordings). You may use
  them commercially. Credit Hi-Fi TTS when you share a voice.
- **Pronunciation:** espeak-ng (GPLv3), installed as its own package. Details: [NOTICE](https://github.com/heynomads/komodo-tts/blob/main/NOTICE).

**Please play fair.** Tell your listeners the speech is made by a computer, and never use it to pass as a real person.
The voices have neutral names on purpose. If you are one of the readers and want your voice taken down,
[open an issue](https://github.com/heynomads/komodo-tts/issues) and we remove it.

Made by [Marvin Salimi](https://github.com/heynomads) ([@Marvin__dario](https://x.com/Marvin__dario)).
