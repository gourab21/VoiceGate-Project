"""Chatterbox (Resemble AI, MIT) zero-shot cloning CLI: the held-out cloner A-HO, never used in fusion training. Run in vg-ho.
The model takes only a reference clip (no reference transcript)."""

from voicegate.attacks.cloners._common import model_dir, run_cli


def load():
    from chatterbox.tts import ChatterboxTTS

    model = ChatterboxTTS.from_local(str(model_dir("heldout")), device="cuda")

    def synth(job: dict):
        wav = model.generate(job["target_text"], audio_prompt_path=job["ref_wav"])
        return wav.squeeze().cpu().numpy(), model.sr

    return synth


if __name__ == "__main__":
    run_cli("heldout", load)
