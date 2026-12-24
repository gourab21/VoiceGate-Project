"""Channel experiment support (E6): re-score the TEST items after a channel (noise, reverb, phone, opus, mp3), with the main CM and the
no-codec-augmentation CM. Dev items (fusion training, thresholds) stay clean; this is the usual train/test channel mismatch.

Writes data/scores/ch_<channel>.tsv with columns id, cm_main, cm_nocodec, asv_snorm, hyp (hyp only for reply/replay items).
Degraded wavs go to $PROJECT_ROOT/tmp/channels/<channel>/ and are deleted after scoring.
Usage: python -m voicegate.gate.channel_scores [--channels noise reverb phone opus mp3]
"""

import argparse
import shutil
import zlib
from multiprocessing import get_context

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from voicegate.attacks.channel import add_noise, codec, reverb
from voicegate.config import project_root
from voicegate.gate.audio_scores import MAIN_CM, build_items

NOCODEC_CM = "checkpoints/cm/xlsr_aasist_nocodec_s0/best.pt"
CHANNELS = ["noise", "reverb", "phone", "opus", "mp3"]
NOISE_SNR_DB = 10.0
_S: dict = {}


def apply(channel: str, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if channel == "noise":
        n, _ = sf.read(_S["noise"][int(rng.integers(len(_S["noise"])))], dtype="float32")
        return add_noise(x, n, NOISE_SNR_DB, rng)
    if channel == "reverb":
        r, _ = sf.read(_S["rir"][int(rng.integers(len(_S["rir"])))], dtype="float32")
        return reverb(x, r)
    return codec(x, channel)


def _degrade(job):
    channel, id_, src, dst = job
    x, sr = sf.read(src, dtype="float32")
    assert sr == 16000
    y = apply(channel, x if x.ndim == 1 else x[:, 0], np.random.default_rng(zlib.crc32(f"{channel}{id_}".encode())))
    sf.write(dst, np.clip(y, -1, 1), 16000, subtype="PCM_16")
    return dst


def score_channel(root, df: pd.DataFrame, channel: str) -> pd.DataFrame:
    from voicegate.agent.speech import ASR
    from voicegate.cm_train.models import build
    from voicegate.cm_train.score import score_files
    from voicegate.cm_train.train import rir_files
    from voicegate.gate.asv import SpeakerVerifier

    out = root / f"data/scores/ch_{channel}.tsv"
    if out.exists():
        return pd.read_csv(out, sep="\t", keep_default_na=False)
    noise = pd.read_csv(root / "data/processed/musan/manifest.csv")
    _S["noise"] = [str(root / p) for p in noise[noise.path.str.contains("/noise/")].path]
    _S["rir"] = [f for f in rir_files(root / "data/raw/rirs") if "real_rirs_isotropic_noises" in f]
    tmp = root / "tmp/channels" / channel
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    jobs = [(channel, r.id, str(root / r.path), str(tmp / f"{i}.wav")) for i, r in enumerate(df.itertuples())]
    with get_context("fork").Pool(16) as pool:
        paths = list(
            tqdm(pool.imap(_degrade, jobs, chunksize=64), total=len(jobs), desc=f"{channel}: degrade", mininterval=60)
        )
    res = pd.DataFrame({"id": df.id})
    for name, ckpt in (("cm_main", MAIN_CM), ("cm_nocodec", NOCODEC_CM)):
        model = build("xlsr_aasist", str(root / ckpt)).to("cuda").eval()
        res[name] = score_files(model, paths, batch=32, progress=True)
        del model
    asv = SpeakerVerifier(root)
    res["asv_snorm"] = [
        asv.score(p, o)["snorm"]
        for p, o in tqdm(zip(paths, df.owner_id, strict=True), total=len(paths), desc="asv", mininterval=60)
    ]
    asr = ASR(root / "models/asr/faster-whisper-large-v3-turbo")
    need = df.role.isin(["clone_reply", "genuine_reply"]).to_numpy()
    res["hyp"] = [
        asr.transcribe(p) if n else ""
        for p, n in tqdm(zip(paths, need, strict=True), total=len(paths), desc="asr", mininterval=60)
    ]
    res.to_csv(out, sep="\t", index=False, float_format="%.5f")
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def score_nocodec_clean(root, df: pd.DataFrame) -> None:
    """Clean scores of the no-codec CM for every item (fusion for the nocodec condition is refitted on dev)."""
    from voicegate.cm_train.models import build
    from voicegate.cm_train.score import score_files

    out = root / "data/scores/cm_nocodec.tsv"
    if out.exists():
        return
    model = build("xlsr_aasist", str(root / NOCODEC_CM)).to("cuda").eval()
    cm = score_files(model, [str(root / p) for p in df.path], batch=32, progress=True)
    pd.DataFrame({"id": df.id, "cm": cm}).to_csv(out, sep="\t", index=False, float_format="%.5f")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", nargs="+", default=CHANNELS)
    a = ap.parse_args()
    root = project_root()
    df = build_items(root)
    score_nocodec_clean(root, df)
    # E6 uses the 10 s reference only (keeps the ASR pass short): genuine audio and phrase recordings, and clones with a 10 s reference
    test = df[
        (df.split == "test")
        & df.role.isin(["genuine_audio", "genuine_reply", "clone_cmd", "clone_reply"])
        & df.clip_len.isin([0, 10])
    ].reset_index(drop=True)
    for ch in a.channels:
        score_channel(root, test, ch)
        print(f"{ch} done", flush=True)


if __name__ == "__main__":
    main()
