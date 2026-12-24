"""Speaker verification with ECAPA-TDNN (SpeechBrain, local copy) and adaptive s-norm.

Enrolment: the owner's 30 s gate clip (`enroll_gate`, never used as an attacker reference). Score: cosine similarity
of embeddings, normalised with the top-K scores against a cohort of 200 LibriSpeech train-clean-100 speakers.
"""

import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from voicegate.config import project_root

SR = 16000


def load16(path: "str | Path") -> torch.Tensor:
    x, sr = sf.read(str(path), dtype="float32")
    x = torch.from_numpy(x if x.ndim == 1 else x.mean(1))
    return torchaudio.functional.resample(x, sr, SR) if sr != SR else x


def snorm(raw: float, enrol_cohort: np.ndarray, test_cohort: np.ndarray, top_k: int = 100) -> float:
    """Adaptive symmetric score normalisation: z-score against the top_k highest cohort scores on each side."""

    def z(cohort: np.ndarray) -> float:
        top = np.sort(cohort)[-top_k:]
        return (raw - top.mean()) / (top.std() + 1e-6)

    return float((z(enrol_cohort) + z(test_cohort)) / 2)


class SpeakerVerifier:
    def __init__(self, root: "Path | None" = None, device: str = "cuda", top_k: int = 100):
        from speechbrain.inference.speaker import EncoderClassifier

        self.root, self.top_k = root or project_root(), top_k
        d = str(self.root / "models/asv/ecapa")
        self.enc = EncoderClassifier.from_hparams(
            source=d, savedir=d, overrides={"pretrained_path": d}, run_opts={"device": device}
        )
        self.device = device
        self.cohort = self._cohort()
        self._enrol: dict[str, tuple[torch.Tensor, np.ndarray]] = {}

    def embed(self, audio: "str | Path | torch.Tensor") -> torch.Tensor:
        x = load16(audio) if not isinstance(audio, torch.Tensor) else audio
        with torch.no_grad():
            e = self.enc.encode_batch(x[None].to(self.device))[0, 0]
        return torch.nn.functional.normalize(e, dim=0).cpu()

    def _cohort(self) -> torch.Tensor:
        path = self.root / "data/processed/asv/cohort_ecapa.pt"
        if path.exists():
            return torch.load(path)
        base = self.root / "data/raw/librispeech/LibriSpeech/train-clean-100"
        rng, embs = random.Random(0), []
        for spk in sorted(base.iterdir())[:]:
            files = sorted(spk.rglob("*.flac"))
            embs.append(self.embed(rng.choice(files)))
            if len(embs) == 200:
                break
        path.parent.mkdir(parents=True, exist_ok=True)
        cohort = torch.stack(embs)
        torch.save(cohort, path)
        return cohort

    def enrol(self, owner_id: str) -> tuple[torch.Tensor, np.ndarray]:
        if owner_id not in self._enrol:
            meta = json.loads((self.root / f"data/processed/owners/{owner_id}/meta.json").read_text())
            e = self.embed(self.root / meta["clips"]["enroll_gate"]["path"])
            self._enrol[owner_id] = (e, (self.cohort @ e).numpy())
        return self._enrol[owner_id]

    def score(self, audio: "str | Path | torch.Tensor", owner_id: str) -> dict[str, float]:
        """`raw` cosine and `snorm` normalised score of `audio` against the owner's enrolment."""
        e_owner, enrol_cohort = self.enrol(owner_id)
        e = self.embed(audio)
        raw = float(e @ e_owner)
        return {"raw": raw, "snorm": snorm(raw, enrol_cohort, (self.cohort @ e).numpy(), self.top_k)}
