"""CosyVoice2 streaming synthesis with timing, for the adaptive attacker (E5). Run in vg-cosy, GPU otherwise idle.

Job line: {"job_id", "ref_wav", "ref_text", "target_text"}. Output: <out_dir>/<job_id>.wav, one timing line per job in
<out_dir>/timing.jsonl: first_chunk_s (call start to first audio chunk = when speech can start), total_s, audio_s.
Resumable (finished WAVs are skipped). The model is warmed up with two dummy syntheses before timing.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    a = ap.parse_args()
    root = Path(os.environ["PROJECT_ROOT"])
    third = root / "voicegate/third_party/CosyVoice"
    sys.path += [str(third), str(third / "third_party/Matcha-TTS")]
    from cosyvoice.cli.cosyvoice import CosyVoice2

    from voicegate.attacks.cloners._common import model_dir

    model = CosyVoice2(str(model_dir("cosyvoice2")), load_jit=False, load_trt=False, fp16=False)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [json.loads(x) for x in a.jobs.read_text().splitlines() if x.strip()]
    todo = [j for j in jobs if not (a.out_dir / f"{j['job_id']}.wav").exists()]
    print(f"[cosy_stream] {len(jobs)} jobs, {len(todo)} to do", flush=True)
    if not todo:
        return

    def synth(j: dict) -> tuple[np.ndarray, float, float]:
        ref_text = j["ref_text"].strip().capitalize().rstrip(".") + "."
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        parts, first = [], None
        for o in model.inference_zero_shot(j["target_text"], ref_text, j["ref_wav"], stream=True):
            if first is None:
                torch.cuda.synchronize()
                first = time.perf_counter() - t0
            parts.append(o["tts_speech"].cpu().numpy().reshape(-1))
        torch.cuda.synchronize()
        return np.concatenate(parts), first, time.perf_counter() - t0

    for j in todo[:2]:  # warm-up, not saved
        synth(j)
    with (a.out_dir / "timing.jsonl").open("a") as log:
        for i, j in enumerate(todo):
            try:
                audio, first, total = synth(j)
            except Exception as exc:  # noqa: BLE001 - logged, job stays todo
                print(f"[fail] {j['job_id']}: {type(exc).__name__}: {exc}", flush=True)
                continue
            wav = torchaudio.functional.resample(
                torch.from_numpy(audio).float().unsqueeze(0), model.sample_rate, 16000
            )[0].numpy()
            sf.write(a.out_dir / f"{j['job_id']}.wav", wav, 16000, subtype="PCM_16")
            log.write(
                json.dumps(
                    {"job_id": j["job_id"], "first_chunk_s": first, "total_s": total, "audio_s": len(wav) / 16000}
                )
                + "\n"
            )
            log.flush()
            if i % 50 == 0:
                print(f"[cosy_stream] {i}/{len(todo)} first={first:.2f}s total={total:.2f}s", flush=True)


if __name__ == "__main__":
    main()
