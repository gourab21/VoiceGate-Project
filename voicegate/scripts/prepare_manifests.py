#!/usr/bin/env python
"""Build manifest CSVs under data/processed/<name>/ and print counts and durations.

Columns: utt_id, speaker_id, path (relative to PROJECT_ROOT), duration_s, transcript, split, label, attack_type, gender
LibriSpeech, MUSAN and RIRs are already 16 kHz, so their manifests point at the raw files (no second copy).
VCTK is resampled from 48 kHz to 16 kHz FLAC under data/processed/vctk/ (one microphone).

Usage: python scripts/prepare_manifests.py librispeech|musan|rirs|vctk|asvspoof5 [...]
"""

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import soundfile as sf

ROOT = Path(os.environ["PROJECT_ROOT"])
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"
FIELDS = ["utt_id", "speaker_id", "path", "duration_s", "transcript", "split", "label", "attack_type", "gender"]
WORKERS = 16


def duration(path: Path) -> "tuple[float, int, int]":
    i = sf.info(path)
    return i.frames / i.samplerate, i.samplerate, i.channels


def write(name: str, rows: list, require_16k: bool = True, extra: "tuple[str, ...]" = ()) -> None:
    """rows: dicts with 'file' (absolute Path) plus the manifest fields."""
    with ProcessPoolExecutor(WORKERS) as ex:
        infos = list(ex.map(duration, [r["file"] for r in rows], chunksize=64))
    bad = 0
    for r, (dur, sr, ch) in zip(rows, infos):
        bad += sr != 16000 or ch != 1
        r["path"] = str(r.pop("file").relative_to(ROOT))
        r["duration_s"] = f"{dur:.3f}"
    (OUT / name).mkdir(parents=True, exist_ok=True)
    with (OUT / name / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, [*FIELDS, *extra], restval="")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["utt_id"]))
    for split in sorted({r["split"] for r in rows}):
        sub = [r for r in rows if r["split"] == split]
        spk = {r["speaker_id"] for r in sub} - {""}
        hours = sum(float(r["duration_s"]) for r in sub) / 3600
        print(f"[{name}] {split:22s} utts={len(sub):7d} speakers={len(spk):4d} hours={hours:8.2f}")
    if bad and require_16k:
        print(f"[{name}] note: {bad} files are not 16 kHz mono (resample on load)")


def librispeech() -> None:
    base = RAW / "librispeech/LibriSpeech"
    gender = {}
    for line in (base / "SPEAKERS.TXT").read_text(errors="replace").splitlines():
        if not line.startswith(";"):
            parts = [p.strip() for p in line.split("|")]
            gender[parts[0]] = parts[1]
    rows = []
    for subset in ("dev-clean", "test-clean", "train-clean-100"):
        for trans in sorted((base / subset).glob("*/*/*.trans.txt")):
            for line in trans.read_text().splitlines():
                uid, text = line.split(" ", 1)
                spk = uid.split("-")[0]
                rows.append(
                    {
                        "utt_id": uid,
                        "speaker_id": spk,
                        "file": trans.parent / f"{uid}.flac",
                        "transcript": text,
                        "split": subset,
                        "label": "bonafide",
                        "gender": gender.get(spk, ""),
                    }
                )
    write("librispeech", rows)


def musan() -> None:
    base = RAW / "musan/musan"
    write(
        "musan",
        [
            {"utt_id": p.stem, "speaker_id": "", "file": p, "split": p.relative_to(base).parts[0], "label": "noise"}
            for p in base.rglob("*.wav")
        ],
    )


def rirs() -> None:
    base = RAW / "rirs/RIRS_NOISES"
    rows = []
    for p in base.rglob("*.wav"):
        parts = p.relative_to(base).parts
        split = parts[0] if parts[0] != "simulated_rirs" else f"simulated_{parts[1]}"
        rows.append({"utt_id": "_".join(parts)[:-4], "speaker_id": "", "file": p, "split": split, "label": "rir"})
    write("rirs", rows, require_16k=False)


def asvspoof5() -> None:
    """Track-1 protocols plus the track-2 enrollment files. Trial lists are read from the protocols directly."""
    base = RAW / "asvspoof5"
    parts = [
        ("train", "ASVspoof5.train.tsv", "flac_T"),
        ("dev", "ASVspoof5.dev.track_1.tsv", "flac_D"),
        ("eval", "ASVspoof5.eval.track_1.tsv", "flac_E_eval"),
    ]
    rows = []
    for split, proto, folder in parts:
        for line in (base / proto).read_text().splitlines():
            spk, uid, gender, codec, codec_q, _seed, _tag, attack, key, _ = line.split()
            rows.append(
                {
                    "utt_id": uid,
                    "speaker_id": spk,
                    "file": base / folder / f"{uid}.flac",
                    "split": split,
                    "label": key,
                    "attack_type": "" if attack == "bonafide" else attack,
                    "gender": gender,
                    "codec": "" if codec == "-" else codec,
                    "codec_q": "" if codec_q in "-0" else codec_q,
                }
            )
    for split, folder in (("dev", "flac_D"), ("eval", "flac_E_eval")):
        for line in (base / f"ASVspoof5.{split}.track_2.enroll.tsv").read_text().splitlines():
            spk, uids = line.split()
            rows += [
                {
                    "utt_id": u,
                    "speaker_id": spk,
                    "file": base / folder / f"{u}.flac",
                    "split": f"{split}_enroll",
                    "label": "bonafide",
                }
                for u in uids.split(",")
            ]
    write("asvspoof5", rows, extra=("codec", "codec_q"))
    for split, *_ in parts:
        sub = [r for r in rows if r["split"] == split]
        n_bona = sum(r["label"] == "bonafide" for r in sub)
        print(
            f"[asvspoof5] {split:5s} bonafide={n_bona} spoof={len(sub) - n_bona} "
            f"attacks={len({r['attack_type'] for r in sub} - {''})}"
        )


def _resample(job: "tuple[Path, Path]") -> None:
    import numpy as np
    import soxr

    src, dst = job
    if dst.exists():
        return
    x, sr = sf.read(src, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    y = soxr.resample(x, sr, 16000)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.flac")
    sf.write(tmp, np.clip(y, -1.0, 1.0), 16000, subtype="PCM_16")
    tmp.replace(dst)


def vctk() -> None:
    found = sorted((RAW / "vctk").rglob("speaker-info.txt"))
    if not found:
        sys.exit("VCTK not extracted yet")
    base = found[0].parent
    wavdir = next(d for d in (base / "wav48_silence_trimmed", base / "wav48") if d.is_dir())
    gender, accent = {}, {}
    for line in found[0].read_text().splitlines()[1:]:
        p = line.split()
        if len(p) >= 4:
            gender[p[0]], accent[p[0]] = p[2], p[3]
    rows, jobs = [], []
    for spkdir in sorted(d for d in wavdir.iterdir() if d.is_dir()):
        spk = spkdir.name
        files = sorted(spkdir.glob("*_mic1.flac")) or sorted(spkdir.glob("*_mic2.flac")) or sorted(spkdir.glob("*.wav"))
        for src in files:
            uid = src.stem.replace("_mic1", "").replace("_mic2", "")
            dst = OUT / "vctk/wav16" / spk / f"{uid}.flac"
            txt = base / "txt" / spk / f"{uid}.txt"
            if not txt.exists():  # a few speakers have no transcripts; they cannot be used
                continue
            jobs.append((src, dst))
            rows.append(
                {
                    "utt_id": uid,
                    "speaker_id": spk,
                    "file": dst,
                    "transcript": txt.read_text().strip(),
                    "split": "vctk",
                    "label": "bonafide",
                    "gender": gender.get(spk, ""),
                }
            )
    print(f"[vctk] resampling {len(jobs)} files", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        list(ex.map(_resample, jobs, chunksize=32))
    write("vctk", rows)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["librispeech", "musan", "rirs", "vctk", "asvspoof5"]:
        {"librispeech": librispeech, "musan": musan, "rirs": rirs, "vctk": vctk, "asvspoof5": asvspoof5}[name]()
