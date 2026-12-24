# Third-party terms

The MIT licence in `LICENSE` covers the code written for VoiceGate. It does not cover the models, datasets, external
code or generated audio listed here. Check their current terms before you use them.

## Models

| Model | Licence |
|---|---|
| Qwen3-30B-A3B-Instruct-2507 (AWQ), Qwen3-32B-AWQ, Qwen2.5-7B-Instruct-AWQ | Apache-2.0 |
| faster-whisper large-v3-turbo | MIT |
| ECAPA-TDNN (SpeechBrain), XLS-R 300M, CosyVoice2-0.5B, Kokoro-82M | Apache-2.0 |
| WavLM Base+ SV, AASIST, Vocos, Chatterbox | MIT |
| F5-TTS weights | CC-BY-NC-4.0 (non-commercial) |
| XTTS-v2 | CPML (non-commercial) |

Clips generated with F5-TTS or XTTS-v2 carry the non-commercial terms of those models. `scripts/vg_env.sh` sets
`COQUI_TOS_AGREED=1`, which accepts the CPML for XTTS-v2. Remove that line if you do not accept it.

## Datasets

| Dataset | Licence |
|---|---|
| LibriSpeech, VCTK 0.92 | CC BY 4.0 |
| ASVspoof 5 | ODC-By |
| MUSAN | CC BY 4.0 |
| RIRs and noises (OpenSLR SLR28) | Apache-2.0 |

No audio of these corpora is included. The manifests, the challenge phrases and the transcripts in `data/` are derived from
their metadata and text, so their attribution terms apply.

## External code

`scripts/get_third_party.sh` downloads AASIST, the ASVspoof 5 evaluation package and CosyVoice at fixed commits. They are
not stored here and keep their own licences. The XLS-R back end in `voicegate/voicegate/cm_train/models.py` follows the
AASIST design and imports layers from the AASIST repository, which is released under this licence:

```
Copyright (c) 2021-present NAVER Corp.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
