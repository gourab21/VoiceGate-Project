"""Held-out cloner A-HO (Chatterbox): manifest, CM/ASV/ASR scores and an E2-style trial manifest.

Writes data/vgclone/manifest_heldout.csv (same columns as manifest.csv) and data/scores/heldout_scores.tsv (rows shaped like
audio_scores.tsv, ids `clone:heldout:<job_id>`), which ScoreTable merges when present. Test owners only: nothing in fusion
training or thresholds ever saw this cloner. Usage: python -m voicegate.attacks.heldout
"""

import csv
import json

import pandas as pd
import soundfile as sf
from tqdm import tqdm

from voicegate.config import project_root


def main() -> None:
    from voicegate.agent.speech import ASR
    from voicegate.cm_train.models import build
    from voicegate.cm_train.score import score_files
    from voicegate.gate.asv import SpeakerVerifier
    from voicegate.gate.audio_scores import MAIN_CM

    root = project_root()
    vg = root / "data/vgclone"
    log = {}
    for line in (vg / "heldout/results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("ok"):
            log[r["job_id"]] = r
    rows, man = [], []
    for line in (vg / "jobs/heldout.jsonl").read_text().splitlines():
        j = json.loads(line)
        p = vg / "heldout" / f"{j['job_id']}.wav"
        if j["job_id"] not in log or not p.exists():
            continue
        dur = sf.info(p).duration
        rel = str(p.relative_to(root))
        man.append(
            {
                "job_id": j["job_id"],
                "cloner": "heldout",
                "owner_id": j["owner_id"],
                "kind": j["kind"],
                "item_id": j["item_id"],
                "clip_len": j["clip_len"],
                "path": rel,
                "duration_s": round(dur, 3),
                "sha1": log[j["job_id"]]["sha1"],
                "revision": log[j["job_id"]]["revision"],
                "target_text": j["target_text"],
            }
        )
        rows.append(
            {
                "id": f"clone:heldout:{j['job_id']}",
                "role": "clone_cmd" if j["kind"] == "cmd" else "clone_reply",
                "owner_id": j["owner_id"],
                "cloner": "heldout",
                "clip_len": j["clip_len"],
                "path": rel,
                "text": j["target_text"],
                "item_id": j["item_id"],
                "split": "test",
            }
        )
    with (vg / "manifest_heldout.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(man[0]))
        w.writeheader()
        w.writerows(man)
    df = pd.DataFrame(rows)
    model = build("xlsr_aasist", str(root / MAIN_CM)).to("cuda").eval()
    df["cm"] = score_files(model, [str(root / p) for p in df.path], batch=32, progress=True)
    del model
    asv, asr = SpeakerVerifier(root), ASR(root / "models/asr/faster-whisper-large-v3-turbo")
    df["asv_raw"], df["asv_snorm"] = zip(
        *[
            (s["raw"], s["snorm"])
            for s in (
                asv.score(root / p, o)
                for p, o in tqdm(zip(df.path, df.owner_id, strict=True), total=len(df), mininterval=30)
            )
        ],
        strict=True,
    )
    df["hyp"] = [asr.transcribe(str(root / p)) for p in tqdm(df.path, mininterval=30)]
    df.to_csv(root / "data/scores/heldout_scores.tsv", sep="\t", index=False, float_format="%.5f")
    print(f"{len(df)} held-out clips scored; owners {df.owner_id.nunique()}")


if __name__ == "__main__":
    main()
