"""Set the `wake_asv` threshold on the dev owners: ECAPA + s-norm EER operating point.

Target trials: an owner's held-out utterances vs the owner's gate enrolment. Non-target trials: the same utterances
vs the enrolments of 3 other dev owners (zero-effort impostors, the usual voice-match setting).
Writes checkpoints/gate/wake_asv/threshold.json (frozen afterwards) and results/gate/wake_asv_dev_scores.tsv.
"""

import json
import random

import pandas as pd

from voicegate.cm_train.metrics import cm_metrics
from voicegate.config import project_root
from voicegate.gate.asv import SpeakerVerifier, snorm


def main(per_owner: int = 20, impostors: int = 3, seed: int = 0, verifier=None, name: str = "wake_asv") -> None:
    root, rng = project_root(), random.Random(seed)
    proc = root / "data/processed"
    dev = [o["owner_id"] for o in json.loads((proc / "owners.json").read_text()) if o["split"] == "dev"]
    asv, rows = verifier or SpeakerVerifier(), []
    for o in dev:
        meta = json.loads((proc / f"owners/{o}/meta.json").read_text())
        for h in meta["heldout"][:per_owner]:
            e = asv.embed(root / h["path"])
            for target, enrol_owner in [(1, o)] + [(0, p) for p in rng.sample([d for d in dev if d != o], impostors)]:
                e_o, cohort_o = asv.enrol(enrol_owner)
                raw = float(e @ e_o)
                rows.append(
                    {
                        "utt": h["utt_id"],
                        "owner": o,
                        "enrol_owner": enrol_owner,
                        "target": target,
                        "raw": raw,
                        "snorm": snorm(raw, cohort_o, (asv.cohort @ e).numpy(), asv.top_k),
                    }
                )
    df = pd.DataFrame(rows)
    out = root / "results/gate" / ("" if name == "wake_asv" else name)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "wake_asv_dev_scores.tsv", sep="\t", index=False, float_format="%.5f")
    res = {}
    for key in ("raw", "snorm"):
        m = cm_metrics(df[key], df.target == 1)
        res[key] = {"eer_percent": m["eer"], "threshold": m["eer_threshold"]}
    res.update(
        score_used="snorm", n_target=int(df.target.sum()), n_nontarget=int((1 - df.target).sum()), dev_owners=len(dev)
    )
    ck = root / "checkpoints/gate" / name
    ck.mkdir(parents=True, exist_ok=True)
    (ck / "threshold.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
