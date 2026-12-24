"""Per owner: gate enrollment (30 s), attacker references (3/10/30 s) and held-out genuine utterances.

All three groups use disjoint source utterances. Audio is silence-trimmed (VAD) and set to -23 LUFS.
Writes data/processed/owners/<owner_id>/{*.wav, meta.json}. Resumable: owners with meta.json are skipped.

Usage: python -m voicegate.data.extract_clips
"""

import json
import random
import warnings

import numpy as np
import pandas as pd
import pyloudnorm
import soundfile as sf
from faster_whisper.vad import VadOptions, get_speech_timestamps
from tqdm import tqdm

from voicegate.agent.speech import ASR
from voicegate.config import load_config, project_root
from voicegate.data.textnorm import normalize

SR = 16000
GAP = int(0.15 * SR)
TARGETS = {"enroll_gate": 29.9, "ref_3": 3.0, "ref_10": 10.0, "ref_30": 29.9}  # CosyVoice2 rejects > 30 s
LUFS = -23.0
MAX_HELDOUT, MIN_HELDOUT = 60, 20
POOL = 150  # shuffled utterances considered per owner (VCTK has ~400; trimming them all is wasted work)


def trim(x: np.ndarray) -> np.ndarray:
    """Cut leading and trailing silence, keeping 100 ms of padding."""
    speech = get_speech_timestamps(x, VadOptions(min_silence_duration_ms=200), sampling_rate=SR)
    if not speech:
        return x
    pad = SR // 10
    return x[max(speech[0]["start"] - pad, 0) : speech[-1]["end"] + pad]


def loudnorm(x: np.ndarray) -> np.ndarray:
    meter = pyloudnorm.Meter(SR, block_size=min(0.4, len(x) / SR * 0.9))
    level = meter.integrated_loudness(x.astype(np.float64))
    if np.isfinite(level):
        x = x * 10 ** ((LUFS - level) / 20)
    peak = np.abs(x).max()
    return (x * 0.99 / peak if peak > 0.99 else x).astype(np.float32)


class Utt:
    def __init__(self, utt_id: str, path: str, text: str):
        self.id, self.path, self.text = utt_id, path, text
        self._audio = None

    @property
    def audio(self) -> np.ndarray:
        if self._audio is None:
            x, sr = sf.read(project_root() / self.path, dtype="float32")
            assert sr == SR
            self._audio = trim(x)
        return self._audio


def cut_at_word(utt: Utt, max_s: float, asr: ASR) -> "tuple[np.ndarray, str] | None":
    """Longest word-aligned prefix of at most `max_s` seconds, only if the recogniser agrees with the transcript."""
    _, words = asr.transcribe(utt.audio, words=True, vad=False)
    if normalize(" ".join(w for w, _, _ in words)) != normalize(utt.text):
        return None
    n = sum(end <= max_s - 0.05 for _, _, end in words)
    if not n:
        return None
    stop = words[n - 1][2] + 0.05
    if n < len(words):
        stop = min(stop, (words[n - 1][2] + words[n][1]) / 2)
    return utt.audio[: int(stop * SR)], " ".join(w for w, _, _ in words[:n])


def short_clip(pool: list[Utt], limit: int, tol: int, asr: ASR) -> "tuple[np.ndarray, str, list[str]] | None":
    """One utterance of nearly the target length: a whole one if it fits, otherwise a longer one cut at a word."""
    for utt in pool:
        if limit - tol <= len(utt.audio) <= limit:
            pool.remove(utt)
            return utt.audio, utt.text, [utt.id]
    for utt in pool:
        if len(utt.audio) > limit and (cut := cut_at_word(utt, limit / SR, asr)) and len(cut[0]) >= limit - tol:
            pool.remove(utt)
            return cut[0], cut[1], [utt.id]
    return None


def build_clip(pool: list[Utt], target_s: float, asr: ASR) -> "tuple[np.ndarray, str, list[str]]":
    """Take utterances from `pool` (removing them) until close to `target_s`, cutting the last one if needed."""
    limit, tol = int(target_s * SR), int(max(0.5, 0.05 * target_s) * SR)
    if target_s <= 5 and (single := short_clip(pool, limit, tol, asr)):
        return single
    parts, texts, ids, total = [], [], [], 0
    for utt in list(pool):
        if limit - total <= tol:
            break
        extra = len(utt.audio) + (GAP if parts else 0)
        if total + extra <= limit:
            parts.append(utt.audio)
            texts.append(utt.text)
            ids.append(utt.id)
            total += extra
            pool.remove(utt)
    if limit - total > tol:
        room = (limit - total - (GAP if parts else 0)) / SR
        for utt in list(pool):
            if len(utt.audio) / SR <= room or (cut := cut_at_word(utt, room, asr)) is None:
                continue
            if len(cut[0]) < SR:
                continue
            parts.append(cut[0])
            texts.append(cut[1])
            ids.append(utt.id)
            pool.remove(utt)
            break
    silence = np.zeros(GAP, dtype=np.float32)
    audio = np.concatenate([p for part in parts for p in (silence, part)][1:])
    return audio, " ".join(texts), ids


def process(owner: dict, rows: pd.DataFrame, asr: ASR, out, seed: int) -> dict:
    rng = random.Random(f"{seed}-{owner['owner_id']}")
    utts = [Utt(r.utt_id, r.path, r.transcript) for r in rows.sort_values("utt_id").itertuples()]
    rng.shuffle(utts)
    utts = utts[:POOL]
    out.mkdir(parents=True, exist_ok=True)
    meta = {**owner, "clips": {}, "heldout": []}

    def save(name: str, audio: np.ndarray) -> str:
        sf.write(out / f"{name}.wav", loudnorm(audio), SR, subtype="PCM_16")
        return str((out / f"{name}.wav").relative_to(project_root()))

    for name, target in TARGETS.items():
        audio, text, ids = build_clip(utts, target, asr)
        meta["clips"][name] = {
            "path": save(name, audio),
            "text": text,
            "source_utts": ids,
            "duration_s": round(len(audio) / SR, 3),
        }
    for utt in utts[:MAX_HELDOUT]:
        meta["heldout"].append(
            {
                "utt_id": utt.id,
                "path": save(f"held_{utt.id}", utt.audio),
                "text": utt.text,
                "duration_s": round(len(utt.audio) / SR, 3),
            }
        )
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    warnings.filterwarnings("ignore", message="Possible clipped samples")
    cfg = load_config()
    root = project_root()
    processed = root / cfg.paths.processed
    owners = json.loads((processed / "owners.json").read_text())
    manifests = {
        c: pd.read_csv(processed / c / "manifest.csv", dtype={"speaker_id": str}) for c in ("librispeech", "vctk")
    }
    asr = ASR(root / cfg.paths.asr_model, cfg.device)
    summary = []
    for owner in tqdm(owners):
        out = processed / "owners" / owner["owner_id"]
        if (out / "meta.json").exists():
            meta = json.loads((out / "meta.json").read_text())
        else:
            df = manifests[owner["corpus"]]
            meta = process(owner, df[df.speaker_id == owner["speaker_id"]], asr, out, cfg.seed)
        summary.append(
            {
                "owner": owner["owner_id"],
                "heldout": len(meta["heldout"]),
                **{k: v["duration_s"] for k, v in meta["clips"].items()},
            }
        )
    table = pd.DataFrame(summary).set_index("owner")
    print(table.describe().loc[["min", "50%", "max"]].to_string())
    short = table[table.heldout < MIN_HELDOUT]
    print(f"owners with < {MIN_HELDOUT} held-out utterances: {list(short.index)}")


if __name__ == "__main__":
    main()
