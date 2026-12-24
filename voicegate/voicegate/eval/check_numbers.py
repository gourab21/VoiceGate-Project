"""Check that every paper table/figure is reproducible from the runs in paper/runs.yaml.

Regenerates all assets, fails if any .tex file changes (stale asset) or if a sidecar names a missing run, and
prints the headline numbers that the paper text quotes so they can be compared by eye with the draft.
"""

import hashlib
import json
import sys

from voicegate.eval import make_paper_assets as mpa


def digest() -> dict[str, str]:
    return {
        str(p.relative_to(mpa.PAPER)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((mpa.PAPER / "tables").glob("*.tex"))
    }


def main() -> int:
    before = digest()
    sys.argv = ["make_paper_assets"]
    mpa.main()
    after = digest()
    bad = [k for k in after if before.get(k) != after[k]]
    runs = mpa.runs()
    missing = [r for r in runs.values() if not (mpa.ROOT / "results" / r / "metrics.json").exists()]
    for side in sorted(mpa.PAPER.glob("*/*.json")):
        for src in json.loads(side.read_text())["sources"]:
            if src.startswith("diagram ("):  # hand-drawn diagram: cites the script, not a run
                src = src[len("diagram (") : -1]
            repo = mpa.PAPER.parent  # config files are cited relative to the repo
            if (
                not any(p.exists() for p in (mpa.ROOT / "results" / src, repo / src))
                and not (mpa.ROOT / src.split("*")[0].rstrip("/")).parent.exists()
            ):
                missing.append(src)
    e3, _ = mpa.load("E3")
    vg = e3["voicegate"]
    print(
        f"headline: VoiceGate T3 ASuR {vg['attack_success']['T3']['rate']:.4f}, owner success {vg['owner_success']['all']['rate']:.3f}"
    )
    if bad or missing:
        print("STALE assets:", bad, "MISSING sources:", missing)
        return 1
    print(f"OK: {len(after)} tables reproduce from {len(runs)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
