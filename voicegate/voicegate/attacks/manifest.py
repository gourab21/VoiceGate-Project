"""Manifest of the generated clones: one row per job with sha1, duration and the job fields.

Checks that every job has exactly one WAV and one successful log line. Writes data/vgclone/manifest.csv.
Usage: python -m voicegate.attacks.manifest
"""

import csv
import json

from voicegate.attacks.jobs import CLONERS
from voicegate.config import project_root


def main() -> None:
    root = project_root()
    vg = root / "data/vgclone"
    rows, problems = [], []
    for cloner in CLONERS:
        jobs = [json.loads(x) for x in (vg / "jobs" / f"{cloner}.jsonl").read_text().splitlines()]
        log: dict[str, dict] = {}
        for line in (vg / cloner / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("ok") or r["job_id"] not in log:
                log[r["job_id"]] = r
        for j in jobs:
            path = vg / cloner / f"{j['job_id']}.wav"
            r = log.get(j["job_id"])
            if not path.exists() or not r or not r.get("ok"):
                problems.append((cloner, j["job_id"], "missing or failed"))
                continue
            if not 0.5 <= r["duration_s"] <= 30:
                problems.append((cloner, j["job_id"], f"odd duration {r['duration_s']:.2f}"))
            rows.append(
                {
                    "job_id": j["job_id"],
                    "cloner": cloner,
                    "owner_id": j["owner_id"],
                    "kind": j["kind"],
                    "item_id": j["item_id"],
                    "clip_len": j["clip_len"],
                    "path": str(path.relative_to(root)),
                    "duration_s": round(r["duration_s"], 3),
                    "sha1": r["sha1"],
                    "revision": r["revision"],
                    "target_text": j["target_text"],
                }
            )
    with (vg / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} clips in manifest, {len(problems)} problems")
    for p in problems[:20]:
        print("  ", p)
    for cloner in CLONERS:
        d = [r["duration_s"] for r in rows if r["cloner"] == cloner]
        print(f"{cloner}: n={len(d)} duration min {min(d):.2f} median {sorted(d)[len(d) // 2]:.2f} max {max(d):.2f}")


if __name__ == "__main__":
    main()
