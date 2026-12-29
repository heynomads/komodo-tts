# Komodo next to other small open models

We ran every model ourselves on the same Mac, with the same eight texts (narration, dialogue, an explainer, an excited
announcement, an assistant's answer, news, a private letter, a sales pitch; 407 words together). Each model used its own
package, its default settings and its own voices.

## Speed and size

One MacBook Pro (M4 Pro), on mains power, 27 Dec 2026. Four of the texts, three rounds, the models taking turns; the
fastest round counts, because other programs were running. "20x" means 20 seconds of speech for every second of work.

| model | parameters | licence | speed on this Mac |
|---|---|---|---|
| Phonon 31M | 31M | Apache-2.0 | 49x real time |
| Kokoro | 82M | Apache-2.0 | 21x (15x without the graphics chip) |
| **Komodo** | **107M** | Apache-2.0 code, [open voices](../WEIGHTS.md) | **20x** (8x without the graphics chip) |
| Pocket TTS | 100M | CC BY 4.0 | 12x |
| KittenTTS 2 Mini | 82M | Apache-2.0 | 7x |
| Supertonic 3 | 99M | OpenRAIL | 7x |

Kokoro and Komodo ran on the graphics chip. Pocket TTS, KittenTTS and Supertonic ran on the processor, as their packages do
by default, so the fair comparison for them is Komodo's 8x. Phonon chooses its own device. Its newer 4.5M, 6.8M and 13M
versions (December 2026, non-commercial licence) are not in this test. Parameters are as each project states them; Phonon's
31M is 41M with its audio decoder. Komodo's voices read more
slowly than most (118-168 words a minute, Kokoro 178-211), so they make more seconds of speech from the same text, which
flatters this number a little.

## Words

The table below also shows how many words a speech recogniser (Whisper small) heard differently from the text. Lower is
better, and about 1 to 2 % is the recogniser's own noise ("clean up" / "cleanup", "buoy" / "boy").

## Sound: the automatic score, and why we don't rank by it

UTMOS is a network trained to guess how listeners would rate a recording, from 1 to 5. It is the usual automatic score
for synthetic speech.

| model | voice | UTMOS | words misheard |
|---|---|---|---|
| Kokoro | af_heart | 4.53 | 1.6 % |
| KittenTTS 2 Mini | Danny | 4.51 | 1.6 % |
| Supertonic 3 | F1 | 4.50 | 2.2 % |
| KittenTTS 2 Mini | Martha | 4.49 | 1.6 % |
| Supertonic 3 | M1 | 4.45 | 1.7 % |
| KittenTTS 2 Mini | Eleanor | 4.45 | 1.6 % |
| Phonon 31M | Easton | 4.44 | 1.3 % |
| Pocket TTS | alba | 4.41 | 1.3 % |
| Kokoro | bf_emma | 4.39 | 2.0 % |
| Kokoro | am_michael | 4.38 | 1.8 % |
| **Komodo** | willow | 4.38 | 2.2 % |
| Pocket TTS | michael | 4.38 | 1.3 % |
| **Komodo** | heron | 4.25 | 1.0 % |
| **Komodo** | granite | 4.12 | 1.6 % |
| **Komodo** | basalt | 4.07 | 2.3 % |
| **Komodo** | timber | 3.82 | 3.9 % |
| **Komodo** | maple | 3.80 | 1.5 % |

By this score Komodo is **not** the best small model: its best voice sits level with Kokoro's British voice and below
several others.

Then we gave the same test to **real people**. We took 72 sentences that six real narrators read aloud (12 each, held-out
clips of the dataset our voices learned from, none used in training), and had every model read the same sentences.

| who reads | UTMOS | scored above the real narrator |
|---|---|---|
| Kokoro (af_heart) | 4.50 | 72 of 72 |
| KittenTTS 2 Mini (Danny) | 4.49 | 72 of 72 |
| Supertonic 3 (F1) | 4.48 | 72 of 72 |
| Phonon 31M (Easton) | 4.42 | 70 of 72 |
| Pocket TTS (alba) | 4.39 | 70 of 72 |
| **Komodo** (the voice trained on that narrator) | 4.08 | 58 of 72 |
| **the real narrators** | 3.89 |  |

The score prefers every one of these models to the people. It is not only background noise in home recordings: among the
24 cleanest clips the three models at the top still win 24 of 24. A test that prefers synthetic speech to the real narrator
can't tell which voice sounds more human. That cuts both ways: it doesn't show that Komodo sounds better either.

The limits: six narrators, one dataset of volunteer audiobook recordings, one scoring model (`utmos22_strong`).

**Pace.** On the same 72 sentences (five takes each) the six voices take, in the median, 5 % longer than their narrators.
A few draws used to come out rushed: willow's default take of the first sentence needed 8.5 s where its narrator took
11.2 s. Since 29 Dec a draw planned more than 15 % faster than the voice's narrator usually reads is drawn again (each
voice knows that pace). Nothing is slowed down, and faster readings within that range stay as they are, as people's do.
This replaced 24 of the 360 takes; the other 336 are exactly as before. That first sentence now takes 9.8 s. Takes more
than 15 % faster than the narrator's own reading of the same sentence fell from 8 % to 6 % (the narrators read some
sentences much slower than they usually do), more than 25 % faster from 1.9 % to 1.4 %. The replacements keep their
melody: the pitch range of willow's was 4.7 semitones against 4.6 for the takes they replaced, basalt's 5.7 against 5.5.
Komodo's rows in both tables were measured again; the scores barely moved (4.07 to 4.08 on the 72 sentences).

We have not run a listening test with independent listeners, and we have not compared Komodo with paid services.

## Very short sentences

Twelve one- and two-word sentences ("Yes.", "Why?", "Stop."), two takes each, in all six voices: Whisper misheard 13 of
144, all of them single syllables. That is Komodo's weakest spot.
