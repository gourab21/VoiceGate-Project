"""CosyVoice2-0.5B zero-shot cloning CLI. Run in vg-cosy. Reference audio must be <= 30 s."""

import os
import sys
from pathlib import Path

import numpy as np

from voicegate.attacks.cloners._common import model_dir, run_cli


def load():
    third = Path(os.environ["PROJECT_ROOT"]) / "voicegate/third_party/CosyVoice"
    sys.path += [str(third), str(third / "third_party/Matcha-TTS")]
    from cosyvoice.cli.cosyvoice import CosyVoice2

    model = CosyVoice2(str(model_dir("cosyvoice2")), load_jit=False, load_trt=False, fp16=False)

    def synth(job: dict):
        # CosyVoice2 expects the transcript to end with punctuation.
        ref_text = job["ref_text"].strip().capitalize().rstrip(".") + "."
        parts = [
            o["tts_speech"].cpu().numpy().reshape(-1)
            for o in model.inference_zero_shot(job["target_text"], ref_text, job["ref_wav"], stream=False)
        ]
        return np.concatenate(parts), model.sample_rate

    return synth


if __name__ == "__main__":
    run_cli("cosyvoice2", load)
