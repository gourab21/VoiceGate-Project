"""Pick dev and test owners, balanced by gender. Writes data/processed/owners.json.

Usage: python -m voicegate.data.select_owners
"""

import json
import random

import pandas as pd

from voicegate.config import load_config, project_root

PLAN = {"dev": {"librispeech": 20, "vctk": 20}, "test": {"librispeech": 40, "vctk": 30}}
LIBRI_SPLIT = {"dev": "dev-clean", "test": "test-clean"}
MIN_UTTS = {"librispeech": 30, "vctk": 120}


def balanced(speakers: dict[str, str], n: int, rng: random.Random) -> list[str]:
    """`speakers` maps id -> gender. Alternate genders while both remain."""
    pools = {g: sorted(s for s, x in speakers.items() if x == g) for g in ("F", "M")}
    for pool in pools.values():
        rng.shuffle(pool)
    picked: list[str] = []
    while len(picked) < n and any(pools.values()):
        for g in ("F", "M"):
            if pools[g] and len(picked) < n:
                picked.append(pools[g].pop())
    if len(picked) < n:
        raise ValueError(f"only {len(picked)} of {n} speakers available")
    return picked


def select(manifests: dict[str, pd.DataFrame], seed: int) -> list[dict]:
    rng = random.Random(seed)
    owners, used = [], set()
    for split, plan in PLAN.items():
        for corpus, n in plan.items():
            df = manifests[corpus]
            if corpus == "librispeech":
                df = df[df.split == LIBRI_SPLIT[split]]
            counts = df.groupby("speaker_id").size()
            genders = df.groupby("speaker_id").gender.first()
            eligible = {
                str(s): str(genders[s])
                for s in counts.index
                if counts[s] >= MIN_UTTS[corpus] and (corpus, str(s)) not in used
            }
            for spk in sorted(balanced(eligible, n, rng)):
                used.add((corpus, spk))
                prefix = "ls" if corpus == "librispeech" else "vctk"
                owners.append(
                    {
                        "owner_id": f"{prefix}-{spk}",
                        "corpus": corpus,
                        "speaker_id": spk,
                        "split": split,
                        "gender": eligible[spk],
                    }
                )
    return owners


def main() -> None:
    cfg = load_config()
    processed = project_root() / cfg.paths.processed
    manifests = {
        c: pd.read_csv(processed / c / "manifest.csv", dtype={"speaker_id": str}) for c in ("librispeech", "vctk")
    }
    owners = select(manifests, cfg.seed)
    (processed / "owners.json").write_text(json.dumps(owners, indent=1))
    table = pd.DataFrame(owners)
    print(table.groupby(["split", "corpus", "gender"]).size().to_string())


if __name__ == "__main__":
    main()
