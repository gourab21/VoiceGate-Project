"""XTTS-v2 cloning CLI (CPML, non-commercial). Run in vg-xtts. ref_text is not used."""

from voicegate.attacks.cloners._common import model_dir, run_cli


def load():
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    d = model_dir("xtts")
    config = XttsConfig()
    config.load_json(str(d / "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=str(d), use_deepspeed=False)
    model.cuda().eval()

    def synth(job: dict):
        # Use the whole reference (up to 30 s) so the clip-length condition has an effect.
        latent, speaker = model.get_conditioning_latents(
            audio_path=[job["ref_wav"]], max_ref_length=30, gpt_cond_len=30, gpt_cond_chunk_len=6
        )
        out = model.inference(job["target_text"], "en", latent, speaker)
        return out["wav"], config.audio.output_sample_rate

    return synth


if __name__ == "__main__":
    run_cli("xtts", load)
