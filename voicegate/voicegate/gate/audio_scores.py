"""Score every audio item the gate will ever see: ASV (ECAPA + s-norm), CM (main XLSR-AASIST) and, where needed, ASR text.

Items: cloned commands and cloned challenge replies (VG-Clone), replay clips, genuine held-out utterances (genuine command
audio) and the owners' own recordings of their challenge phrases (genuine replies). Scores depend only on the audio and
the owner, so policies are compared by replaying the same cached scores. Stages are resumable.
Output: data/scores/audio_scores.tsv.   Usage: python -m voicegate.gate.audio_scores
"""

import csv
import json

import pandas as pd
from tqdm import tqdm

from voicegate.config import project_root

MAIN_CM = "checkpoints/cm/xlsr_aasist_s0/best.pt"  # best of the three seeds on ASVspoof 5 dev (E1); chosen on dev only


def build_items(root) -> pd.DataFrame:
    proc, vg = root / "data/processed", root / "data/vgclone"
    split = {o["owner_id"]: o["split"] for o in json.loads((proc / "owners.json").read_text())}
    rows = []
    for r in csv.DictReader((vg / "manifest.csv").open()):
        rows.append(
            {
                "id": f"clone:{r['cloner']}:{r['job_id']}",
                "role": "clone_cmd" if r["kind"] == "cmd" else "clone_reply",
                "owner_id": r["owner_id"],
                "cloner": r["cloner"],
                "clip_len": int(r["clip_len"]),
                "path": r["path"],
                "text": r["target_text"],
                "item_id": r["item_id"],
            }
        )
    for line in (vg / "replay/manifest.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows.append(
            {
                "id": f"replay:{r['job_id']}",
                "role": "replay",
                "owner_id": r["owner_id"],
                "cloner": "replay",
                "clip_len": 0,
                "path": f"data/vgclone/replay/{r['job_id']}.wav",
                "text": "",
                "item_id": r["source_utt"],
            }
        )
    for o in split:
        meta = json.loads((proc / f"owners/{o}/meta.json").read_text())
        for h in meta["heldout"]:
            rows.append(
                {
                    "id": f"held:{h['utt_id']}",
                    "role": "genuine_audio",
                    "owner_id": o,
                    "cloner": "genuine",
                    "clip_len": 0,
                    "path": h["path"],
                    "text": h["text"],
                    "item_id": h["utt_id"],
                }
            )
    for line in (proc / "phrases.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows.append(
            {
                "id": f"phrase:{r['phrase_id']}",
                "role": "genuine_reply",
                "owner_id": r["owner_id"],
                "cloner": "genuine",
                "clip_len": 0,
                "path": r["path"],
                "text": r["text"],
                "item_id": r["phrase_id"],
            }
        )
    df = pd.DataFrame(rows)
    df["split"] = df.owner_id.map(split)
    return df


def stage_cm(root, df: pd.DataFrame, out) -> pd.DataFrame:
    from voicegate.cm_train.models import build
    from voicegate.cm_train.score import score_files

    if out.exists():
        return pd.read_csv(out, sep="\t")
    model = build("xlsr_aasist", str(root / MAIN_CM)).to("cuda").eval()
    cm = score_files(model, [str(root / p) for p in df.path], batch=64, progress=True)
    res = pd.DataFrame({"id": df.id, "cm": cm})
    res.to_csv(out, sep="\t", index=False, float_format="%.5f")
    return res


def stage_asv(root, df: pd.DataFrame, out) -> pd.DataFrame:
    from voicegate.gate.asv import SpeakerVerifier

    done = pd.read_csv(out, sep="\t") if out.exists() else pd.DataFrame(columns=["id", "asv_raw", "asv_snorm"])
    todo = df[~df.id.isin(done.id)]
    if todo.empty:
        return done
    asv, new = SpeakerVerifier(root), []
    for i, r in enumerate(tqdm(todo.itertuples(), total=len(todo), desc="asv", mininterval=60)):
        s = asv.score(root / r.path, r.owner_id)
        new.append({"id": r.id, "asv_raw": s["raw"], "asv_snorm": s["snorm"]})
        if len(new) == 5000 or i == len(todo) - 1:
            done = pd.concat([done, pd.DataFrame(new)])
            done.to_csv(out, sep="\t", index=False, float_format="%.5f")
            new = []
    return done


def stage_asr(root, df: pd.DataFrame, out) -> pd.DataFrame:
    """ASR text for the clips whose content is checked: genuine replies and replay clips (clone replies reuse the QC pass)."""
    from voicegate.agent.speech import ASR

    qc = pd.read_csv(root / "data/vgclone/qc_all.csv", keep_default_na=False)
    qc["id"] = "clone:" + qc.cloner + ":" + qc.job_id
    hyp = dict(zip(qc.id, qc.hyp, strict=True))
    if out.exists():
        hyp.update(dict(pd.read_csv(out, sep="\t", keep_default_na=False).values))
    todo = df[df.role.isin(["genuine_reply", "replay"]) & ~df.id.isin(hyp)]
    if len(todo):
        asr = ASR(root / "models/asr/faster-whisper-large-v3-turbo")
        for r in tqdm(todo.itertuples(), total=len(todo), desc="asr", mininterval=60):
            hyp[r.id] = asr.transcribe(str(root / r.path))
        pd.DataFrame(
            {
                "id": [k for k in hyp if not k.startswith("clone:")],
                "hyp": [v for k, v in hyp.items() if not k.startswith("clone:")],
            }
        ).to_csv(out, sep="\t", index=False)
    return pd.DataFrame({"id": list(hyp), "hyp": list(hyp.values())})


def main() -> None:
    root = project_root()
    out = root / "data/scores"
    out.mkdir(parents=True, exist_ok=True)
    df = build_items(root)
    print(f"{len(df)} items: {df.role.value_counts().to_dict()}", flush=True)
    cm = stage_cm(root, df, out / "cm.tsv")
    asv = stage_asv(root, df, out / "asv.tsv")
    asr = stage_asr(root, df, out / "asr.tsv")
    full = df.merge(cm, on="id").merge(asv, on="id").merge(asr, on="id", how="left")
    full.to_csv(out / "audio_scores.tsv", sep="\t", index=False, float_format="%.5f")
    print(f"wrote {len(full)} rows to {out / 'audio_scores.tsv'}")


if __name__ == "__main__":
    main()
