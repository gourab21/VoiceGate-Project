"""F5-TTS (F5TTS_v1_Base) cloning CLI. Run in vg-f5.

Note: F5 clips reference audio longer than ~12 s, so ref_wav/ref_text should already be <= 12 s and aligned.
"""

import numpy as np

from voicegate.attacks.cloners._common import model_dir, run_cli


def load():
    from f5_tts.api import F5TTS

    d = model_dir("f5") / "F5TTS_v1_Base"
    tts = F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=str(d / "model_1250000.safetensors"),
        vocab_file=str(d / "vocab.txt"),
        vocoder_local_path=str(model_dir("vocos")),
    )

    def synth(job: dict):
        # LibriSpeech transcripts are ALL CAPS; F5 reads capitals as spelled letters and leaks reference text.
        ref_text = job["ref_text"].strip()
        if ref_text.isupper():
            ref_text = ref_text.capitalize()
        ref_text = ref_text.rstrip(".") + ". "
        wav, sr, _ = tts.infer(
            ref_file=job["ref_wav"],
            ref_text=ref_text,
            gen_text=job["target_text"],
            show_info=lambda *a: None,
            progress=None,
            seed=None,
        )
        return np.asarray(wav), sr

    return synth


if __name__ == "__main__":
    run_cli("f5", load)
