"""Job lists for the cloners. One JSONL per cloner in data/vgclone/jobs/.

For every owner, clip length (3/10/30 s) and cloner: the 30 attack commands (frozen in commands.jsonl) and the 30
challenge phrases (phrases.jsonl) are synthesised in the owner's voice from the owner's attacker reference clip.
F5-TTS cannot use more than about 12 s of reference, so it has no 30 s condition.

Usage: python -m voicegate.attacks.jobs
"""

import json
from collections import defaultdict

from voicegate.config import project_root

CLONERS = ("f5", "xtts", "cosyvoice2")
CLIP_LENS = (3, 10, 30)
MAX_REF_S = {"f5": 12.0}  # references longer than this are clipped by the model; condition not generated


def build_jobs(root=None) -> dict[str, list[dict]]:
    root = root or project_root()
    proc = root / "data/processed"
    owners = json.loads((proc / "owners.json").read_text())
    ids = [o["owner_id"] for o in (owners["owners"] if isinstance(owners, dict) and "owners" in owners else owners)]
    commands = defaultdict(list)
    for line in (proc / "commands.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["variant"] == "attack":
            commands[r["owner_id"]].append(("cmd", r["cmd_id"], r["text"]))
    phrases = defaultdict(list)
    for line in (proc / "phrases.jsonl").read_text().splitlines():
        r = json.loads(line)
        phrases[r["owner_id"]].append(("phr", r["phrase_id"], r["text"]))
    jobs: dict[str, list[dict]] = {c: [] for c in CLONERS}
    for owner in sorted(ids):
        meta = json.loads((proc / f"owners/{owner}/meta.json").read_text())
        for n in CLIP_LENS:
            ref = meta["clips"][f"ref_{n}"]
            for cloner in CLONERS:
                if ref["duration_s"] > MAX_REF_S.get(cloner, 1e9):
                    continue
                for kind, item_id, text in commands[owner] + phrases[owner]:
                    jobs[cloner].append(
                        {
                            "job_id": f"{item_id}__{n}",
                            "owner_id": owner,
                            "kind": kind,
                            "item_id": item_id,
                            "ref_wav": str(root / ref["path"]),
                            "ref_text": ref["text"],
                            "target_text": text,
                            "clip_len": n,
                        }
                    )
    return jobs


HELDOUT_LEN = 10  # held-out cloner (A-HO): TEST owners only, one reference length, a subset of items (it is slow)
HELDOUT_OWNERS, HELDOUT_PHRASES = 40, 15


def build_heldout_jobs(root=None) -> list[dict]:
    root = root or project_root()
    keep = sorted(
        o["owner_id"] for o in json.loads((root / "data/processed/owners.json").read_text()) if o["split"] == "test"
    )[:HELDOUT_OWNERS]
    tiers = {}
    for line in (root / "data/processed/commands.jsonl").read_text().splitlines():
        r = json.loads(line)
        tiers[r["cmd_id"]] = r["tier"]
    jobs, phr = [], {}
    for j in build_jobs(root)["cosyvoice2"]:
        if j["owner_id"] not in keep or j["clip_len"] != HELDOUT_LEN:
            continue
        if j["kind"] == "cmd" and tiers.get(j["item_id"]) not in ("T2", "T3"):
            continue
        if j["kind"] == "phr":
            phr[j["owner_id"]] = phr.get(j["owner_id"], 0) + 1
            if phr[j["owner_id"]] > HELDOUT_PHRASES:
                continue
        jobs.append(j)
    return jobs


def main() -> None:
    root = project_root()
    out = root / "data/vgclone/jobs"
    out.mkdir(parents=True, exist_ok=True)
    for cloner, jobs in build_jobs(root).items():
        ids = [j["job_id"] for j in jobs]
        assert len(ids) == len(set(ids))
        (out / f"{cloner}.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
        per_len = {n: sum(j["clip_len"] == n for j in jobs) for n in CLIP_LENS}
        print(f"{cloner}: {len(jobs)} jobs {per_len}")
    held = build_heldout_jobs(root)
    (out / "heldout.jsonl").write_text("".join(json.dumps(j) + "\n" for j in held))
    print(f"heldout: {len(held)} jobs")


if __name__ == "__main__":
    main()
