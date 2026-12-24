"""Full quality pass over every clone: WER (faster-whisper) and ECAPA similarity to the owner. Resumable.

Writes data/vgclone/qc*.csv (one row per clip; parallel workers with --shard k/n write qc_shard<k>.csv). `--merge` combines
them into qc_all.csv and lists defective clips (WER above --max_wer, or shorter than 0.5 s) in data/vgclone/qc_flagged.txt
for regeneration (`python -m voicegate.attacks.regen`).
Usage: python -m voicegate.attacks.qc [--shard 0/4] ; python -m voicegate.attacks.qc --merge
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

from voicegate.agent.speech import ASR
from voicegate.attacks.quality import ecapa, load16, wer
from voicegate.config import project_root

FIELDS = ["job_id", "cloner", "owner_id", "kind", "clip_len", "duration_s", "wer", "sim_owner", "sim_other", "hyp"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max_wer", type=float, default=0.5)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument(
        "--redo", default="", help="file of 'cloner<TAB>job_id' lines to check again, written to qc_regen<round>.csv"
    )
    ap.add_argument("--round", type=int, default=0)
    args = ap.parse_args()
    root = project_root()
    vg, proc = root / "data/vgclone", root / "data/processed"
    if args.merge:
        merge(vg, args.max_wer)
        return
    k, n = map(int, args.shard.split("/"))
    rows = list(csv.DictReader((vg / "manifest.csv").open()))[k::n]
    if args.redo:
        wanted = {tuple(line.split("\t")) for line in Path(args.redo).read_text().splitlines()}
        rows = [r for r in rows if (r["cloner"], r["job_id"]) in wanted]
    owners = [o["owner_id"] for o in json.loads((proc / "owners.json").read_text())]
    emb, asr = ecapa(root), ASR(root / "models/asr/faster-whisper-large-v3-turbo")
    enrol = {
        o: emb(load16(root / json.loads((proc / f"owners/{o}/meta.json").read_text())["clips"]["enroll_gate"]["path"]))
        for o in owners
    }
    others = random.Random(0).sample(owners, 20)
    out = vg / (f"qc_regen{args.round}.csv" if args.redo else f"qc_shard{k}.csv")
    done = (
        set()
        if args.redo
        else {
            r["job_id"] + r["cloner"]
            for f in vg.glob("qc*.csv")
            if f.name != "qc_all.csv"
            for r in csv.DictReader(f.open())
        }
    )
    new = not out.exists()
    todo = [r for r in rows if r["job_id"] + r["cloner"] not in done]
    print(f"{len(rows)} clips, {len(todo)} to check", flush=True)
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for i, r in enumerate(todo):
            path = root / r["path"]
            x = load16(path)
            e = emb(x)
            hyp = asr.transcribe(str(path))
            w.writerow(
                {
                    "job_id": r["job_id"],
                    "cloner": r["cloner"],
                    "owner_id": r["owner_id"],
                    "kind": r["kind"],
                    "clip_len": r["clip_len"],
                    "duration_s": r["duration_s"],
                    "wer": round(wer(r["target_text"], hyp), 4),
                    "sim_owner": round(float(e @ enrol[r["owner_id"]]), 4),
                    "sim_other": round(float(np.mean([float(e @ enrol[o]) for o in others if o != r["owner_id"]])), 4),
                    "hyp": hyp,
                }
            )
            if i % 500 == 0:
                f.flush()
                print(f"  {i}/{len(todo)}", flush=True)
    print("shard done", flush=True)


def merge(vg, max_wer: float) -> None:
    seen: dict[str, dict] = {}
    for f in sorted(vg.glob("qc*.csv"), key=lambda p: (p.name.startswith("qc_regen"), p.name)):  # regenerated rows win
        if f.name != "qc_all.csv":
            for r in csv.DictReader(f.open()):
                seen[r["job_id"] + r["cloner"]] = r
    rows = list(seen.values())
    with (vg / "qc_all.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if float(r["wer"]) > max_wer or float(r["duration_s"]) < 0.5]
    (vg / "qc_flagged.txt").write_text("".join(f"{r['cloner']}\t{r['job_id']}\n" for r in bad))
    print(f"{len(rows)} clips checked, flagged {len(bad)}")


if __name__ == "__main__":
    main()
