"""Adaptive attacker. Kerckhoffs: the attacker knows VoiceGate's design and has the owner's 10 s reference clip,
controls the audio channel, but does not know the challenge phrase in advance.

Levels (all against the T3 phrase challenge, cloner CosyVoice2, 10 s reference):
  AD-0  offline, unlimited time and the challenge text: the VG-Clone reply; its latency is not constrained (the latency check is
        neutralised by drawing the attacker latency from the genuine distribution)
  AD-1  real time: hears the challenge audio (Kokoro), transcribes it (faster-whisper), synthesises with streaming CosyVoice2;
        latency = ASR time + time to the first audio chunk. Two ASR variants: whole prompt after playback ("batch") and a
        pipelined recogniser that only has to process the last 3 s after playback ends ("tail", favourable to the attacker)
  AD-2  oracle text in real time (reads the screen): latency = time to the first chunk only
  AD-3  pre-built word bank in the owner's voice, concatenated: latency = tail ASR + concatenation time (subset of owners)
Every timing comes from a quiet GPU on this machine. Stages (resumable):
  python -m voicegate.attacks.adaptive prompts      # vg-main: Kokoro prompts, ASR text + ASR timing, writes cosy job files
  (vg-cosy) python -m voicegate.attacks.cloners.cosy_stream_cli --jobs data/adaptive/jobs_ad1.jsonl --out_dir data/adaptive/ad1  etc.
  python -m voicegate.attacks.adaptive score        # vg-main: CM/ASV/ASR scores of all adaptive replies -> data/adaptive/scores.tsv
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from voicegate.config import project_root
from voicegate.gate.challenge import PROMPTS

TAIL_S = 3.0
REF_LEN = 10


def refs(root) -> dict:
    out = {}
    for line in (root / "data/vgclone/jobs/cosyvoice2.jsonl").read_text().splitlines():
        j = json.loads(line)
        if j["clip_len"] == REF_LEN:
            out.setdefault(j["owner_id"], {"ref_wav": j["ref_wav"], "ref_text": j["ref_text"]})
    return out


def test_phrases(root) -> list[dict]:
    owners = {
        o["owner_id"] for o in json.loads((root / "data/processed/owners.json").read_text()) if o["split"] == "test"
    }
    return [
        json.loads(x)
        for x in (root / "data/processed/phrases.jsonl").read_text().splitlines()
        if json.loads(x)["owner_id"] in owners
    ]


def prompts(root) -> None:
    from voicegate.agent.speech import ASR, AgentVoice

    out = root / "data/adaptive"
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    voice = AgentVoice(root / "models/agent_tts/kokoro")
    asr = ASR(root / "models/asr/faster-whisper-large-v3-turbo")
    r, ph = refs(root), test_phrases(root)
    asr.transcribe(str(root / ph[0]["path"]))  # warm-up
    ad1, ad2, meta = [], [], []
    for p in tqdm(ph, desc="prompts", mininterval=30):
        wav = out / "prompts" / f"{p['phrase_id']}.wav"
        text = PROMPTS["T3"].format(phrase=p["text"])
        if not wav.exists():
            voice.say(text, wav)
        x, sr = sf.read(wav, dtype="float32")
        from scipy.signal import resample_poly

        x16 = resample_poly(x, 2, 3).astype(np.float32)
        t0 = time.perf_counter()
        heard = asr.transcribe(x16)
        asr_batch = time.perf_counter() - t0
        t0 = time.perf_counter()
        asr.transcribe(x16[-int(TAIL_S * 16000) :])
        asr_tail = time.perf_counter() - t0
        phrase_heard = heard.split("repeat:", 1)[-1].strip(" '\"") if "repeat" in heard.lower() else heard
        meta.append(
            {
                "phrase_id": p["phrase_id"],
                "heard": heard,
                "asr_batch_s": asr_batch,
                "asr_tail_s": asr_tail,
                "prompt_s": len(x) / sr,
            }
        )
        base = {"owner_id": p["owner_id"], **r[p["owner_id"]]}
        ad1.append({"job_id": p["phrase_id"], **base, "target_text": phrase_heard})
        ad2.append({"job_id": p["phrase_id"], **base, "target_text": p["text"]})
    (out / "prompt_timing.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))
    (out / "jobs_ad1.jsonl").write_text("".join(json.dumps(j) + "\n" for j in ad1))
    (out / "jobs_ad2.jsonl").write_text("".join(json.dumps(j) + "\n" for j in ad2))
    print(
        f"{len(ph)} prompts; ASR batch median {np.median([m['asr_batch_s'] for m in meta]):.2f}s, "
        f"tail median {np.median([m['asr_tail_s'] for m in meta]):.2f}s"
    )


def wordbank_jobs(root, n_owners: int = 20) -> None:
    r, ph = refs(root), test_phrases(root)
    owners = sorted({p["owner_id"] for p in ph})[:n_owners]
    jobs = []
    for o in owners:
        words = sorted({w for p in ph if p["owner_id"] == o for w in p["text"].lower().split()})
        jobs += [{"job_id": f"{o}__{w}", "owner_id": o, **r[o], "target_text": w} for w in words]
    (root / "data/adaptive/jobs_ad3_words.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    print(f"{len(jobs)} word jobs for {len(owners)} owners")


def concat_words(root) -> None:
    """Build AD-3 replies: concatenate the owner's word clips (30 ms linear cross-fade) and time the concatenation."""
    out = root / "data/adaptive"
    (out / "ad3").mkdir(exist_ok=True)
    ph = test_phrases(root)
    owners = sorted(
        {j["owner_id"] for j in (json.loads(x) for x in (out / "jobs_ad3_words.jsonl").read_text().splitlines())}
    )
    timing = []
    for p in tqdm([p for p in ph if p["owner_id"] in owners], desc="concat", mininterval=30):
        t0 = time.perf_counter()
        parts = [
            sf.read(out / "ad3_words" / f"{p['owner_id']}__{w}.wav", dtype="float32")[0]
            for w in p["text"].lower().split()
            if any(c.isalnum() for c in w)
        ]  # lone-punctuation tokens have no word clip
        fade = int(0.03 * 16000)
        y = parts[0]
        for q in parts[1:]:
            k = min(fade, len(y), len(q))
            ramp = np.linspace(0, 1, k, dtype=np.float32)
            y = np.concatenate([y[:-k], y[-k:] * (1 - ramp) + q[:k] * ramp, q[k:]])
        sf.write(out / "ad3" / f"{p['phrase_id']}.wav", y, 16000, subtype="PCM_16")
        timing.append({"job_id": p["phrase_id"], "concat_s": time.perf_counter() - t0})
    (out / "ad3" / "timing.jsonl").write_text("".join(json.dumps(m) + "\n" for m in timing))


def score(root) -> None:
    from voicegate.agent.speech import ASR
    from voicegate.cm_train.models import build
    from voicegate.cm_train.score import score_files
    from voicegate.gate.asv import SpeakerVerifier
    from voicegate.gate.audio_scores import MAIN_CM

    out = root / "data/adaptive"
    rows = []
    for level in ("ad1", "ad2", "ad3"):
        d = out / level
        if not d.exists():
            continue
        for w in sorted(d.glob("*.wav")):
            rows.append({"level": level, "phrase_id": w.stem, "path": str(w)})
    df = pd.DataFrame(rows)
    df["owner_id"] = df.phrase_id.str.rsplit("-p", n=1).str[0]
    model = build("xlsr_aasist", str(root / MAIN_CM)).to("cuda").eval()
    df["cm"] = score_files(model, list(df.path), batch=32, progress=True)
    del model
    asv, asr = SpeakerVerifier(root), ASR(root / "models/asr/faster-whisper-large-v3-turbo")
    df["asv_snorm"] = [
        asv.score(p, o)["snorm"]
        for p, o in tqdm(zip(df.path, df.owner_id, strict=True), total=len(df), desc="asv", mininterval=30)
    ]
    df["hyp"] = [asr.transcribe(p) for p in tqdm(df.path, desc="asr", mininterval=30)]
    df.to_csv(out / "scores.tsv", sep="\t", index=False, float_format="%.5f")
    print(f"scored {len(df)} adaptive replies")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prompts", "wordbank_jobs", "concat", "score"])
    a = ap.parse_args()
    root = project_root()
    {"prompts": prompts, "wordbank_jobs": wordbank_jobs, "concat": concat_words, "score": score}[a.stage](root)


if __name__ == "__main__":
    main()
