"""E7 transfer: WavLM-base-plus-SV (x-vector head) as the speaker verifier instead of ECAPA, same enrolment and adaptive s-norm.

Writes data/scores/asv_wavlm.tsv (score of every item against its owner) and checkpoints/gate/wake_asv_wavlm/threshold.json.
Usage: python -m voicegate.gate.asv_wavlm
"""

import random

import pandas as pd
import torch
from tqdm import tqdm

from voicegate.config import project_root
from voicegate.gate.asv import SpeakerVerifier, load16
from voicegate.gate.audio_scores import build_items


class WavlmVerifier(SpeakerVerifier):
    def __init__(self, root=None, device: str = "cuda", top_k: int = 100):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.root, self.top_k, self.device = root or project_root(), top_k, device
        d = str(self.root / "models/asv/wavlm-sv")
        self.fe = AutoFeatureExtractor.from_pretrained(d)
        self.model = WavLMForXVector.from_pretrained(d).to(device).eval()
        self.cohort = self._cohort()
        self._enrol = {}

    def embed(self, audio) -> torch.Tensor:
        x = load16(audio) if not isinstance(audio, torch.Tensor) else audio
        inp = self.fe(x.numpy(), sampling_rate=16000, return_tensors="pt").to(self.device)
        with torch.no_grad():
            e = self.model(**inp).embeddings[0]
        return torch.nn.functional.normalize(e, dim=0).cpu()

    def _cohort(self) -> torch.Tensor:
        path = self.root / "data/processed/asv/cohort_wavlm.pt"
        if path.exists():
            return torch.load(path)
        base = self.root / "data/raw/librispeech/LibriSpeech/train-clean-100"
        rng, embs = random.Random(0), []
        for spk in sorted(base.iterdir()):
            embs.append(self.embed(rng.choice(sorted(spk.rglob("*.flac")))))
            if len(embs) == 200:
                break
        cohort = torch.stack(embs)
        torch.save(cohort, path)
        return cohort


def main() -> None:
    from voicegate.gate import wake_threshold

    root = project_root()
    v = WavlmVerifier(root)
    out = root / "data/scores/asv_wavlm.tsv"
    if not out.exists():
        df = build_items(root)
        rows = [
            {"id": r.id, "asv_snorm": v.score(root / r.path, r.owner_id)["snorm"]}
            for r in tqdm(df.itertuples(), total=len(df), mininterval=60)
        ]
        pd.DataFrame(rows).to_csv(out, sep="\t", index=False, float_format="%.5f")
    wake_threshold.main(verifier=v, name="wake_asv_wavlm")


if __name__ == "__main__":
    main()
