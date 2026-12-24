"""Speech recognition (faster-whisper) and the agent voice (Kokoro). Models load from local folders."""

from pathlib import Path

import numpy as np
import soundfile as sf


class ASR:
    def __init__(self, model_dir: "str | Path", device: str = "cuda"):
        import torch  # noqa: F401 - loads the CUDA libraries (libcublas) that CTranslate2 needs
        from faster_whisper import WhisperModel

        self.model = WhisperModel(str(model_dir), device=device, compute_type="float16")

    def transcribe(self, audio, words: bool = False, vad: bool = True):
        """`audio` is a path or 16 kHz float32 array. Returns text, or (text, [(word, start, end)])."""
        segments, _ = self.model.transcribe(
            audio if isinstance(audio, np.ndarray) else str(audio),
            language="en",
            vad_filter=vad,
            word_timestamps=words,
            temperature=0.0,
            condition_on_previous_text=False,
        )
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments)
        if not words:
            return text
        return text, [(w.word.strip(), w.start, w.end) for s in segments for w in s.words]


class AgentVoice:
    SR = 24000

    def __init__(self, model_dir: "str | Path", voice: str = "af_heart", device: str = "cuda"):
        from kokoro import KModel, KPipeline

        d = Path(model_dir)
        model = (
            KModel(repo_id="hexgrad/Kokoro-82M", config=str(d / "config.json"), model=str(d / "kokoro-v1_0.pth"))
            .to(device)
            .eval()
        )
        self.pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=model)
        self.voice = str(d / f"voices/{voice}.pt")

    def say(self, text: str, path: "str | Path") -> None:
        audio = np.concatenate([r.audio.cpu().numpy() for r in self.pipe(text, voice=self.voice)])
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, audio, self.SR)
