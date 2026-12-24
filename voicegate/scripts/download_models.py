#!/usr/bin/env python
"""Download models into $PROJECT_ROOT/models and record them in models/MODEL_LOCK.json.

Resumable. A revision already in the lock is reused, so a deleted model is re-fetched exactly.

Usage: python scripts/download_models.py [name ...]      (default: all)
"""

import json
import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(os.environ["PROJECT_ROOT"])
MODELS = ROOT / "models"
LOCK = MODELS / "MODEL_LOCK.json"
MIN_FREE_GB = int(os.environ.get("VG_MIN_FREE_GB", "40"))

# name: (repo_id, local sub-path, licence, allow_patterns)
HF = {
    "llm_main": ("stelterlab/Qwen3-30B-A3B-Instruct-2507-AWQ", "llm/qwen3-30b-a3b-awq", "apache-2.0", None),
    "llm_32b": ("Qwen/Qwen3-32B-AWQ", "llm/qwen3-32b-awq", "apache-2.0", None),
    "llm_7b": ("Qwen/Qwen2.5-7B-Instruct-AWQ", "llm/qwen2.5-7b-awq", "apache-2.0", None),
    "omni": ("Qwen/Qwen2.5-Omni-7B", "llm/qwen2.5-omni-7b", "apache-2.0 (HF card says 'other'; verify)", None),
    "asr": ("deepdml/faster-whisper-large-v3-turbo-ct2", "asr/faster-whisper-large-v3-turbo", "mit", None),
    "ecapa": ("speechbrain/spkrec-ecapa-voxceleb", "asv/ecapa", "apache-2.0", None),
    "wavlm_sv": ("microsoft/wavlm-base-plus-sv", "asv/wavlm-sv", "mit (verify: no licence field on HF)", None),
    "xlsr": ("facebook/wav2vec2-xls-r-300m", "cm/xlsr-300m", "apache-2.0", ["*.json", "pytorch_model.bin"]),
    "f5": ("SWivid/F5-TTS", "tts/f5", "cc-by-nc-4.0 (weights)", ["F5TTS_v1_Base/*"]),
    "vocos": ("charactr/vocos-mel-24khz", "tts/vocos", "mit", None),
    "xtts": ("coqui/XTTS-v2", "tts/coqui/xtts_v2", "CPML (non-commercial)", None),
    "cosyvoice2": ("FunAudioLLM/CosyVoice2-0.5B", "tts/cosyvoice2", "apache-2.0", None),
    "kokoro": ("hexgrad/Kokoro-82M", "agent_tts/kokoro", "apache-2.0", None),
}
AASIST_REPO = "https://github.com/clovaai/aasist.git"
ASV5_TOOLS = ("https://github.com/asvspoof-challenge/asvspoof5.git", "fe23d3053a0889b305d98c9e4cadf418c213d972")


def load_lock() -> dict:
    return json.loads(LOCK.read_text()) if LOCK.exists() else {}


def save_lock(lock: dict) -> None:
    tmp = LOCK.with_suffix(".tmp")
    tmp.write_text(json.dumps(lock, indent=2, sort_keys=True))
    tmp.replace(LOCK)


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and ".cache" not in f.parts)


def check_space() -> None:
    free = shutil.disk_usage(ROOT).free / 1e9
    print(f"[space] disk free {free:.0f} GB")
    if free < MIN_FREE_GB + 25:
        sys.exit(f"[abort] disk free {free:.0f} GB is too low")


def fetch_hf(name: str, lock: dict) -> None:
    repo, sub, licence, allow = HF[name]
    rev = lock.get(name, {}).get("revision") or HfApi().model_info(repo).sha
    dest = MODELS / sub
    print(f"[get] {name}: {repo}@{rev[:10]} -> {dest}", flush=True)
    snapshot_download(repo, revision=rev, local_dir=dest, allow_patterns=allow)
    lock[name] = {
        "repo": repo,
        "revision": rev,
        "path": str(dest.relative_to(ROOT)),
        "size_bytes": dir_size(dest),
        "licence": licence,
        "date": str(date.today()),
        "allow_patterns": allow,
        "present": True,
    }


def fetch_aasist(lock: dict) -> None:
    src = ROOT / "voicegate/third_party/aasist"
    if not src.exists():
        subprocess.run(["git", "clone", AASIST_REPO, str(src)], check=True)
    if "aasist" in lock:
        subprocess.run(["git", "-C", str(src), "checkout", "-q", lock["aasist"]["revision"]], check=True)
    rev = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    dest = MODELS / "cm/aasist"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "models/weights/AASIST.pth", dest)
    shutil.copy(src / "config/AASIST.conf", dest)
    lock["aasist"] = {
        "repo": AASIST_REPO,
        "revision": rev,
        "path": str(dest.relative_to(ROOT)),
        "size_bytes": dir_size(dest),
        "licence": "mit",
        "date": str(date.today()),
        "present": True,
    }


def fetch_asv5_tools() -> None:
    """Official ASVspoof 5 scoring code, used by voicegate/cm_train/metrics.py."""
    dest = ROOT / "voicegate/third_party/asvspoof5"
    if not dest.exists():
        subprocess.run(["git", "clone", "-q", ASV5_TOOLS[0], str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", ASV5_TOOLS[1]], check=True)


def main() -> None:
    names = sys.argv[1:] or [*HF, "aasist"]
    MODELS.mkdir(parents=True, exist_ok=True)
    fetch_asv5_tools()
    failed = []
    for name in names:
        check_space()
        lock = load_lock()
        try:
            fetch_aasist(lock) if name == "aasist" else fetch_hf(name, lock)
        except Exception as exc:  # noqa: BLE001 - keep going; report at the end
            print(f"[FAIL] {name}: {exc}", flush=True)
            failed.append(name)
            continue
        save_lock(lock)
        print(f"[ok] {name} {lock[name]['size_bytes'] / 1e9:.2f} GB", flush=True)
    print("[models] ALL DONE" if not failed else f"[models] FAILED: {failed}")


if __name__ == "__main__":
    main()
