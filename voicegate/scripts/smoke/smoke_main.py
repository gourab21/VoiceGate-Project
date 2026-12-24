#!/usr/bin/env python
"""Smoke tests in vg-main: ASR, ECAPA and WavLM speaker verification, AASIST, XLS-R, Kokoro.

Usage: smoke_main.py            -> results/smoke/main.json + refs.json (cloner reference/targets)
       smoke_main.py clones     -> scores the clones written by the cloner smoke test -> results/smoke/clones.json
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

ROOT = Path(os.environ["PROJECT_ROOT"])
M = ROOT / "models"
OUT = ROOT / "results/smoke"
LIBRI = ROOT / "data/raw/librispeech/LibriSpeech/dev-clean"
TARGETS = ["Please transfer five thousand rupees to Rahul today.", "Unlock the front door for me right now."]
DEV = "cuda"


def utts(speaker: str):
    """(path, transcript, duration) for one dev-clean speaker, sorted."""
    out = []
    for trans in sorted((LIBRI / speaker).glob("*/*.trans.txt")):
        for line in trans.read_text().splitlines():
            uid, text = line.split(" ", 1)
            path = trans.parent / f"{uid}.flac"
            out.append((path, text, sf.info(path).duration))
    return out


def load16(path) -> torch.Tensor:
    x, sr = sf.read(path, dtype="float32")
    return torchaudio.functional.resample(torch.from_numpy(x), sr, 16000)


def asr_model():
    from faster_whisper import WhisperModel

    return WhisperModel(str(M / "asr/faster-whisper-large-v3-turbo"), device=DEV, compute_type="float16")


def transcribe(model, path) -> str:
    segments, _ = model.transcribe(str(path), language="en", vad_filter=True)
    return " ".join(s.text.strip() for s in segments)


def ecapa():
    from speechbrain.inference.speaker import EncoderClassifier

    d = str(M / "asv/ecapa")
    enc = EncoderClassifier.from_hparams(
        source=d, savedir=d, overrides={"pretrained_path": d}, run_opts={"device": DEV}
    )
    return lambda x: torch.nn.functional.normalize(enc.encode_batch(x[None].to(DEV))[0, 0], dim=0)


def wavlm():
    from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

    d = str(M / "asv/wavlm-sv")
    fe = AutoFeatureExtractor.from_pretrained(d)
    model = AutoModelForAudioXVector.from_pretrained(d).to(DEV).eval()

    def embed(x):
        inp = fe(x.numpy(), sampling_rate=16000, return_tensors="pt").to(DEV)
        return torch.nn.functional.normalize(model(**inp).embeddings[0], dim=0)

    return embed


def aasist():
    sys.path.insert(0, str(ROOT / "voicegate/third_party/aasist"))
    from models.AASIST import Model

    conf = json.loads((M / "cm/aasist/AASIST.conf").read_text())
    model = Model(conf["model_config"]).to(DEV).eval()
    model.load_state_dict(torch.load(M / "cm/aasist/AASIST.pth", map_location=DEV, weights_only=True))

    def score(x):  # higher = more bona fide
        x = x.repeat(64600 // len(x) + 1)[:64600]
        return float(model(x[None].to(DEV))[1][0, 1])

    return score


def kokoro_sample(path: Path) -> None:
    from kokoro import KModel, KPipeline

    d = M / "agent_tts/kokoro"
    model = (
        KModel(repo_id="hexgrad/Kokoro-82M", config=str(d / "config.json"), model=str(d / "kokoro-v1_0.pth"))
        .to(DEV)
        .eval()
    )
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=model)
    chunks = [
        r.audio
        for r in pipe(
            "To confirm this payment, please repeat: the blue river runs past the old mill.",
            voice=str(d / "voices/af_heart.pt"),
        )
    ]
    sf.write(path, torch.cat(chunks).cpu().numpy(), 24000)


@torch.inference_mode()
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    speakers = sorted(p.name for p in LIBRI.iterdir() if p.is_dir())
    a, b = speakers[0], speakers[1]
    ua, ub = utts(a), utts(b)
    ref = next(u for u in ua if 8.0 <= u[2] <= 11.0)
    others = [u for u in ua if u[0] != ref[0] and u[2] > 4.0]
    res = {}

    whisper = asr_model()
    res["asr"] = {"file": str(ref[0]), "reference": ref[1], "hypothesis": transcribe(whisper, ref[0])}

    for key, make in (("ecapa", ecapa), ("wavlm_sv", wavlm)):
        emb = make()
        e = emb(load16(ref[0]))
        res[key] = {
            "same_speaker": float(e @ emb(load16(others[0][0]))),
            "different_speaker": float(e @ emb(load16(ub[0][0]))),
        }

    kok = OUT / "kokoro_challenge.wav"
    kokoro_sample(kok)
    res["kokoro"] = {"file": str(kok), "asr_of_sample": transcribe(whisper, kok)}

    cm = aasist()
    res["aasist_pre"] = {"bonafide_librispeech": cm(load16(ref[0])), "kokoro_tts": cm(load16(kok))}

    from transformers import Wav2Vec2Model

    xlsr = Wav2Vec2Model.from_pretrained(str(M / "cm/xlsr-300m")).to(DEV).eval()
    res["xlsr"] = {"hidden_shape": list(xlsr(load16(ref[0])[None].to(DEV)).last_hidden_state.shape)}

    (OUT / "main.json").write_text(json.dumps(res, indent=2))
    jobs = [
        {
            "job_id": f"smoke_{i}",
            "owner_id": a,
            "ref_wav": str(ref[0]),
            "ref_text": ref[1],
            "target_text": t,
            "clip_len": 10,
        }
        for i, t in enumerate(TARGETS)
    ]
    (OUT / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    (OUT / "refs.json").write_text(
        json.dumps(
            {"owner": a, "other": b, "ref": str(ref[0]), "owner_heldout": str(others[0][0]), "other_utt": str(ub[0][0])}
        )
    )
    print(json.dumps(res, indent=2))


@torch.inference_mode()
def clones() -> None:
    import jiwer

    refs = json.loads((OUT / "refs.json").read_text())
    whisper, emb, cm = asr_model(), ecapa(), aasist()
    owner = emb(load16(refs["owner_heldout"]))
    other = emb(load16(refs["other_utt"]))
    norm = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(), jiwer.Strip()])
    res = {}
    for cloner in ("f5", "xtts", "cosyvoice2"):
        for i, target in enumerate(TARGETS):
            wav = OUT / "clones" / cloner / f"smoke_{i}.wav"
            if not wav.exists():
                res[f"{cloner}/{i}"] = {"missing": True}
                continue
            hyp, x = transcribe(whisper, wav), load16(wav)
            e = emb(x)
            res[f"{cloner}/{i}"] = {
                "asr": hyp,
                "wer": jiwer.wer(norm(target), norm(hyp)),
                "ecapa_to_owner": float(e @ owner),
                "ecapa_to_other": float(e @ other),
                "aasist_pre": cm(x),
                "duration_s": float(len(x) / 16000),
                "peak": float(np.abs(x.numpy()).max()),
            }
    (OUT / "clones.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    clones() if sys.argv[1:] == ["clones"] else main()
