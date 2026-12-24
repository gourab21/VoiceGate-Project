"""Objective quality of the clones: speaker similarity (ECAPA) and intelligibility (WER).

For a random sample of finished clones per cloner (and per reference length) it reports
  - ECAPA cosine between the clone and the owner's gate enrolment (clones should be closer to the owner than to others)
  - ECAPA cosine between the clone and the enrolments of other owners (mean over a fixed random set)
  - WER of faster-whisper against the target text (voicegate.data.textnorm.normalize)
  - the same similarities for the owner's own genuine held-out utterances, as the reference level
and exports a spot-check folder for listening. Usage:
  python -m voicegate.attacks.quality --per_group 40 --spot 10
"""

import argparse
import csv
import json
import random
import shutil
from datetime import datetime

import jiwer
import numpy as np
import soundfile as sf
import torch
import torchaudio

from voicegate.agent.speech import ASR
from voicegate.attacks.jobs import CLONERS
from voicegate.config import project_root
from voicegate.data.textnorm import normalize


def wer(target: str, hyp: str) -> float:
    ref, hyp = normalize(target), normalize(hyp)
    return float(jiwer.wer(ref, hyp)) if ref else float("nan")


def load16(path) -> torch.Tensor:
    x, sr = sf.read(str(path), dtype="float32")
    x = torch.from_numpy(x if x.ndim == 1 else x.mean(1))
    return torchaudio.functional.resample(x, sr, 16000) if sr != 16000 else x


def ecapa(root, device="cuda"):
    from speechbrain.inference.speaker import EncoderClassifier

    d = str(root / "models/asv/ecapa")
    enc = EncoderClassifier.from_hparams(
        source=d, savedir=d, overrides={"pretrained_path": d}, run_opts={"device": device}
    )
    return lambda x: torch.nn.functional.normalize(enc.encode_batch(x[None].to(device))[0, 0], dim=0).cpu()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per_group", type=int, default=40, help="clones per (cloner, clip length, kind)")
    ap.add_argument("--spot", type=int, default=10, help="clones per cloner copied to results/spotcheck")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root, rng = project_root(), random.Random(args.seed)
    proc, vg = root / "data/processed", root / "data/vgclone"
    out = root / "results/cp4" / f"quality_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    owners = [o["owner_id"] for o in json.loads((proc / "owners.json").read_text())]
    emb, asr = ecapa(root), ASR(root / "models/asr/faster-whisper-large-v3-turbo")
    enrol = {
        o: emb(load16(root / json.loads((proc / f"owners/{o}/meta.json").read_text())["clips"]["enroll_gate"]["path"]))
        for o in owners
    }
    others = rng.sample(owners, 20)

    rows = []
    for cloner in CLONERS:
        jobs = [json.loads(x) for x in (vg / "jobs" / f"{cloner}.jsonl").read_text().splitlines()]
        done = [j for j in jobs if (vg / cloner / f"{j['job_id']}.wav").exists()]
        groups: dict = {}
        for j in done:
            groups.setdefault((j["clip_len"], j["kind"]), []).append(j)
        for (n, kind), js in sorted(groups.items()):
            for j in rng.sample(js, min(args.per_group, len(js))):
                path = vg / cloner / f"{j['job_id']}.wav"
                x = load16(path)
                e = emb(x)
                rows.append(
                    {
                        "cloner": cloner,
                        "clip_len": n,
                        "kind": kind,
                        "job_id": j["job_id"],
                        "owner_id": j["owner_id"],
                        "sim_owner": float(e @ enrol[j["owner_id"]]),
                        "sim_other": float(np.mean([float(e @ enrol[o]) for o in others if o != j["owner_id"]])),
                        "wer": wer(j["target_text"], asr.transcribe(str(path))),
                        "duration_s": len(x) / 16000,
                    }
                )
    # reference level: the owners' own genuine held-out utterances
    pool_owners = sorted({r["owner_id"] for r in rows}) or owners
    for o in rng.sample(pool_owners, min(20, len(pool_owners))):
        meta = json.loads((proc / f"owners/{o}/meta.json").read_text())
        for h in meta["heldout"][:2]:
            e = emb(load16(root / h["path"]))
            rows.append(
                {
                    "cloner": "genuine",
                    "clip_len": 0,
                    "kind": "heldout",
                    "job_id": h["utt_id"],
                    "owner_id": o,
                    "sim_owner": float(e @ enrol[o]),
                    "sim_other": float(np.mean([float(e @ enrol[p]) for p in others if p != o])),
                    "wer": float("nan"),
                    "duration_s": h["duration_s"],
                }
            )
    with (out / "per_clip.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for key in sorted({(r["cloner"], r["clip_len"]) for r in rows}):
        sub = [r for r in rows if (r["cloner"], r["clip_len"]) == key]
        d = {
            "n": len(sub),
            "sim_owner": float(np.mean([r["sim_owner"] for r in sub])),
            "sim_other": float(np.mean([r["sim_other"] for r in sub])),
            "closer_to_owner": float(np.mean([r["sim_owner"] > r["sim_other"] for r in sub])),
        }
        wers = [r["wer"] for r in sub if r["wer"] == r["wer"]]
        if wers:
            d.update(
                wer_mean=float(np.mean(wers)),
                wer_median=float(np.median(wers)),
                frac_wer_over_10=float(np.mean([x > 0.10 for x in wers])),
            )
        summary[f"{key[0]}/{key[1]}"] = d
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    lines = [
        "| cloner/ref s | n | sim owner | sim others | closer to owner | WER mean | WER median | WER>10% |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, d in summary.items():
        lines.append(
            f"| {k} | {d['n']} | {d['sim_owner']:.3f} | {d['sim_other']:.3f} | {d['closer_to_owner']:.2f} | "
            + (
                f"{d['wer_mean']:.3f} | {d['wer_median']:.3f} | {d['frac_wer_over_10']:.2f} |"
                if "wer_mean" in d
                else "- | - | - |"
            )
        )
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

    for cloner in CLONERS:  # spot-check set for listening
        pool = [r for r in rows if r["cloner"] == cloner]
        dest = root / "results/spotcheck" / cloner
        dest.mkdir(parents=True, exist_ok=True)
        jobs = {
            json.loads(x)["job_id"]: json.loads(x) for x in (vg / "jobs" / f"{cloner}.jsonl").read_text().splitlines()
        }
        notes = []
        for r in rng.sample(pool, min(args.spot, len(pool))):
            j = jobs[r["job_id"]]
            shutil.copy(vg / cloner / f"{r['job_id']}.wav", dest / f"{r['job_id']}.wav")
            notes.append(f"{r['job_id']}  owner={r['owner_id']}  ref={r['clip_len']}s  text: {j['target_text']}")
        (dest / "NOTES.txt").write_text("\n".join(notes) + "\n")
    print(f"written {out}")


if __name__ == "__main__":
    main()
