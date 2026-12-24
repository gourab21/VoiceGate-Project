"""Shared job handling for the cloner CLIs. Stdlib + numpy + soundfile + torchaudio only (runs in every cloner env).

Job line:    {"job_id", "owner_id", "ref_wav", "ref_text", "target_text", "clip_len"}
Output:      <out_dir>/<job_id>.wav (16 kHz mono PCM16) and one line per job in <out_dir>/results.jsonl
Resumable:   jobs whose WAV already exists are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

OUT_SR = 16000
Synth = Callable[[dict], "tuple[np.ndarray, int]"]


def model_revision(name: str) -> str:
    lock = json.loads((Path(os.environ["PROJECT_ROOT"]) / "models/MODEL_LOCK.json").read_text())
    return lock[name]["revision"]


def model_dir(name: str) -> Path:
    root = Path(os.environ["PROJECT_ROOT"])
    return root / json.loads((root / "models/MODEL_LOCK.json").read_text())[name]["path"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def job_seed(base: int, job_id: str) -> int:
    """Per-job seed, so a resumed run gives the same audio as an uninterrupted one."""
    return (base + int(hashlib.sha1(job_id.encode()).hexdigest()[:8], 16)) % (2**31)


def run_cli(cloner: str, load: Callable[[], Synth]) -> None:
    ap = argparse.ArgumentParser(description=f"{cloner} zero-shot cloning CLI")
    ap.add_argument("--jobs", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [json.loads(x) for x in args.jobs.read_text().splitlines() if x.strip()]
    todo = [j for j in jobs if not (args.out_dir / f"{j['job_id']}.wav").exists()]
    print(f"[{cloner}] {len(jobs)} jobs, {len(todo)} to do", flush=True)
    if not todo:
        return
    synth = load()
    revision = model_revision(cloner)
    failed = 0
    with (args.out_dir / "results.jsonl").open("a") as log:
        for job in todo:
            out = args.out_dir / f"{job['job_id']}.wav"
            rec = {"job_id": job["job_id"], "cloner": cloner, "revision": revision}
            try:
                rec["seed"] = job_seed(args.seed, job["job_id"])
                seed_all(rec["seed"])
                t0 = time.perf_counter()
                wav, sr = synth(job)
                rec["synth_s"] = time.perf_counter() - t0
                x = torch.from_numpy(np.asarray(wav, dtype=np.float32).reshape(-1))
                x = torchaudio.functional.resample(x, sr, OUT_SR).numpy()
                tmp = out.with_suffix(".tmp.wav")
                sf.write(tmp, np.clip(x, -1.0, 1.0), OUT_SR, subtype="PCM_16")
                tmp.replace(out)
                rec.update(ok=True, duration_s=len(x) / OUT_SR, sha1=hashlib.sha1(out.read_bytes()).hexdigest())
                rec["rtf"] = rec["synth_s"] / max(rec["duration_s"], 1e-6)
            except Exception as exc:  # noqa: BLE001 - record and continue; failed jobs have no WAV, so a re-run retries them
                failed += 1
                rec.update(ok=False, error=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
            log.write(json.dumps(rec) + "\n")
            log.flush()
    print(f"[{cloner}] done, {failed} failed", flush=True)
    if failed:
        raise SystemExit(1)
