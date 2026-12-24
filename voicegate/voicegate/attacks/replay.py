"""A-RP replay attack: genuine owner audio played through a simulated loudspeaker in a room and re-recorded.

Chain: band-pass 150 Hz to 7.5 kHz (small speaker), mild soft clipping, a real room impulse response, microphone noise
at 35 dB SNR, level matched to the original. Output has the input's length. Seeded; the parameters of every clip are
written to data/vgclone/replay/manifest.jsonl.
Usage: python -m voicegate.attacks.replay [--per_owner 10]
"""

import argparse
import hashlib
import json

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from voicegate.attacks.channel import reverb
from voicegate.cm_train.train import rir_files
from voicegate.config import project_root

SR = 16000


def replay(
    x: np.ndarray, rir: np.ndarray, rng: np.random.Generator, drive: "float | None" = None, snr_db: float = 35.0
) -> np.ndarray:
    drive = float(rng.uniform(1.2, 2.0)) if drive is None else drive
    y = sosfilt(butter(2, 150, "highpass", fs=SR, output="sos"), x)
    y = sosfilt(butter(4, 7500, "lowpass", fs=SR, output="sos"), y)
    y = np.tanh(drive * y / (np.max(np.abs(y)) + 1e-9)) / np.tanh(drive)
    y = reverb(y.astype(np.float32), rir)
    noise = rng.standard_normal(len(y)).astype(np.float32)
    y = y + noise * np.sqrt(np.mean(y**2) / 10 ** (snr_db / 10))
    rms_x, rms_y = np.sqrt(np.mean(x**2)), np.sqrt(np.mean(y**2))
    y = y * (rms_x / rms_y) if rms_y > 0 else y
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per_owner", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = project_root()
    proc, out = root / "data/processed", root / "data/vgclone/replay"
    out.mkdir(parents=True, exist_ok=True)
    real = [f for f in rir_files(root / "data/raw/rirs") if "real_rirs_isotropic_noises" in f]
    manifest = out / "manifest.jsonl"
    seen = {json.loads(x)["job_id"] for x in manifest.read_text().splitlines()} if manifest.exists() else set()
    n = 0
    with manifest.open("a") as log:
        for o in json.loads((proc / "owners.json").read_text()):
            meta = json.loads((proc / f"owners/{o['owner_id']}/meta.json").read_text())
            for h in meta["heldout"][: args.per_owner]:
                job_id = f"{o['owner_id']}__{h['utt_id']}"
                if job_id in seen and (out / f"{job_id}.wav").exists():
                    continue
                rng = np.random.default_rng(int(hashlib.sha1(f"{args.seed}{job_id}".encode()).hexdigest()[:8], 16))
                rir_path = real[int(rng.integers(len(real)))]
                x, sr = sf.read(root / h["path"], dtype="float32")
                assert sr == SR
                rir, rsr = sf.read(rir_path, dtype="float32")
                assert rsr == SR, rsr
                y = replay(x, rir, rng)
                sf.write(out / f"{job_id}.wav", y, SR, subtype="PCM_16")
                log.write(
                    json.dumps(
                        {
                            "job_id": job_id,
                            "owner_id": o["owner_id"],
                            "source_utt": h["utt_id"],
                            "text": h["text"],
                            "rir": rir_path.replace(str(root) + "/", ""),
                        }
                    )
                    + "\n"
                )
                n += 1
    print(f"replay clips written: {n} (dir {out})")


if __name__ == "__main__":
    main()
