"""R9 voice conversion with CosyVoice2 `inference_vc(source_wav, prompt_wav, stream)` (pinned commit in third_party/CosyVoice).
Run in vg-cosy, GPU otherwise idle for the timing.

Job line: {"job_id", "source_wav", "prompt_wav"} (file paths; this commit loads both itself at 16 kHz).
Every job is converted twice after a warm-up: not streaming (audio saved) and streaming (timing only).
Output: <out_dir>/<job_id>.wav (16 kHz PCM16) and <out_dir>/timing.jsonl with first_chunk_s, total_s for both modes.
Usage: python -m voicegate.attacks.rev_vc_cli --jobs JOBS --out_dir DIR [--limit N]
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
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root = Path(os.environ["PROJECT_ROOT"])
    third = root / "voicegate/third_party/CosyVoice"
    sys.path += [str(third), str(third / "third_party/Matcha-TTS")]
    from cosyvoice.cli.cosyvoice import CosyVoice2

    from voicegate.attacks.cloners._common import model_dir

    model = CosyVoice2(str(model_dir("cosyvoice2")), load_jit=False, load_trt=False, fp16=False)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [json.loads(x) for x in a.jobs.read_text().splitlines() if x.strip()]
    if a.limit:
        jobs = jobs[: a.limit]
    todo = [j for j in jobs if not (a.out_dir / f"{j['job_id']}.wav").exists()]
    print(f"[vc] {len(jobs)} jobs, {len(todo)} to do", flush=True)
    if not todo:
        return

    def convert(j: dict, stream: bool):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        parts, first = [], None
        for o in model.inference_vc(j["source_wav"], j["prompt_wav"], stream=stream):
            if first is None:
                torch.cuda.synchronize()
                first = time.perf_counter() - t0
            parts.append(o["tts_speech"].cpu().numpy().reshape(-1))
        torch.cuda.synchronize()
        return np.concatenate(parts), first, time.perf_counter() - t0

    for j in todo[:2]:  # warm-up, not saved
        convert(j, False)
        convert(j, True)
    with (a.out_dir / "timing.jsonl").open("a") as log:
        for i, j in enumerate(todo):
            try:
                audio, first_ns, total_ns = convert(j, False)
                _, first_s, total_s = convert(j, True)
            except Exception as exc:  # noqa: BLE001 - logged, job stays todo
                print(f"[fail] {j['job_id']}: {type(exc).__name__}: {exc}", flush=True)
                continue
            wav = torchaudio.functional.resample(torch.from_numpy(audio).float().unsqueeze(0), model.sample_rate, 16000)[0].numpy()
            sf.write(a.out_dir / f"{j['job_id']}.wav", wav, 16000, subtype="PCM_16")
            src_s = sf.info(j["source_wav"]).duration
            log.write(json.dumps({"job_id": j["job_id"], "nonstream_first_s": first_ns, "nonstream_total_s": total_ns, "stream_first_chunk_s": first_s,
                                  "stream_total_s": total_s, "audio_s": len(wav) / 16000, "source_s": src_s}) + "\n")
            log.flush()
            if i % 100 == 0:
                print(f"[vc] {i}/{len(todo)} stream first {first_s:.2f}s total {total_s:.2f}s, non-stream {total_ns:.2f}s", flush=True)


if __name__ == "__main__":
    main()
