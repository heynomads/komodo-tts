# Weights: what each voice was trained on

Only weights whose **entire** training data is openly licensed are published.

**The library:** [huggingface.co/heynomads/komodo-voices](https://huggingface.co/heynomads/komodo-voices), six English
voices, one folder each: `model.safetensors` (107.1 M parameters, half precision), `styles.safetensors` (the reference
styles of the reader's clips) and `voice.json` (settings and the words of those clips).

| voice | trained on | epoch |
|---|---|---|
| willow | Hi-Fi TTS reader 92 | 17 |
| heron | Hi-Fi TTS reader 9136 | 19 |
| granite | Hi-Fi TTS reader 6097 | 17 |
| basalt | Hi-Fi TTS reader 6670 | 19 |
| timber | Hi-Fi TTS reader 6671 | 19 |
| maple | Hi-Fi TTS reader 11614 | 19 |

- **Data:** [Hi-Fi TTS](https://openslr.org/109) by NVIDIA (Bakhturina, Lavrukhin, Ginsburg, Zhang, 2021), CC BY 4.0,
  made from public-domain LibriVox recordings. We kept the quietest recordings of each reader, denoised them and cut
  them into clips.
- **Base:** `yl4579/StyleTTS2-LibriTTS`, `Models/LibriTTS/epochs_2nd_00020.pth` at revision `3aa7ba7f`; code
  `yl4579/StyleTTS2` at `5cedc71c` (MIT).
- **Recipe:** [docs/TRAINING.md](docs/TRAINING.md).
- **Terms:** the StyleTTS 2 authors ask that listeners be told the speech is synthetic unless the speaker allowed the
  use of their voice; voices from open-access data are exempt in their README. We ask you to say so anyway.
- **Removal:** if you are one of these readers and want your voice taken down,
  [open an issue](https://github.com/heynomads/komodo-tts/issues). We remove it.

Not published: the German base and the vocoder head described in [docs/GERMAN.md](docs/GERMAN.md) and
[docs/VOCODER_HEAD.md](docs/VOCODER_HEAD.md). The scripts are here; the weights are not ready.
