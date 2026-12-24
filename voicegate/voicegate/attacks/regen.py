"""Regenerate clones flagged by the quality pass (qc_flagged.txt) with a different seed.

  python -m voicegate.attacks.regen --round 1      # move flagged WAVs to data/vgclone/_rejected/round1/, write job files
  bash scripts/regen_clones.sh 1                  # synthesise them again (seed = round), then manifest + QC of those clips
Rejected audio is kept, not deleted. After the last round, clips that are still flagged stay in the set and are reported.
"""

import argparse
import json
import shutil
from collections import defaultdict

from voicegate.config import project_root


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--round", type=int, required=True)
    args = ap.parse_args()
    vg = project_root() / "data/vgclone"
    flagged = defaultdict(set)
    for line in (vg / "qc_flagged.txt").read_text().splitlines():
        cloner, job_id = line.split("\t")
        flagged[cloner].add(job_id)
    for cloner, ids in flagged.items():
        jobs = [
            j for j in map(json.loads, (vg / "jobs" / f"{cloner}.jsonl").read_text().splitlines()) if j["job_id"] in ids
        ]
        dest = vg / "_rejected" / f"round{args.round}" / cloner
        dest.mkdir(parents=True, exist_ok=True)
        for j in jobs:
            src = vg / cloner / f"{j['job_id']}.wav"
            if src.exists():
                shutil.move(src, dest / src.name)
        (vg / "jobs" / f"{cloner}_regen{args.round}.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
        (vg / "qc_redo.txt").write_text("".join(f"{c}\t{i}\n" for c, s in flagged.items() for i in sorted(s)))
        print(f"{cloner}: {len(jobs)} clips moved to {dest}")


if __name__ == "__main__":
    main()
