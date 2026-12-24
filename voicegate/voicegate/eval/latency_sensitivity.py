"""Sensitivity of the challenge stage to the ASSUMED genuine reply-latency model.

For each (median, sigma) of the genuine lognormal, refit the full fusion on dev owners, set the T2/T3 thresholds at the target
FAR on dev attacks, and report on test owners: genuine acceptance per single challenge and the attack acceptance (offline
clones, E3 latency model). The attacker side is unchanged. Output: results/latency_sensitivity/metrics.json
Usage: python -m voicegate.eval.latency_sensitivity
"""

import json

import numpy as np

from voicegate.config import project_root
from voicegate.gate import fit_gate
from voicegate.gate.corpus import ScoreTable
from voicegate.gate.eval_gate import weights
from voicegate.gate.fusion import FULL, Fusion, design, threshold_for_far
from voicegate.gate.latency import genuine_latency

MEDIANS = [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
SIGMAS = [0.35, 0.6]


def main() -> None:
    root = project_root()
    t = ScoreTable(root)
    orig = fit_gate.genuine_latency
    out = []
    for sg in SIGMAS:
        for med in MEDIANS:
            fit_gate.genuine_latency = lambda rng, m=med, s=sg: genuine_latency(rng, m, s)
            dev = fit_gate.build_rows(t, "dev")
            test = fit_gate.build_rows(t, "test", seed=1)
            f = Fusion(FULL).fit(design(dev[0], FULL), dev[1], weights(dev[1], dev[2]))
            pd_, pt = f.proba(design(dev[0], FULL)), f.proba(design(test[0], FULL))
            row = {"median": med, "sigma": sg}
            for k in ("t2", "t3"):
                th, _, _ = threshold_for_far(pd_[dev[1] == 0], fit_gate.FARS[k])
                acc = pt >= th
                row[k] = {
                    "genuine_accept": float(acc[test[1] == 1].mean()),
                    "attack_accept": float(acc[test[1] == 0].mean()),
                }
            out.append(row)
            print(row, flush=True)
    fit_gate.genuine_latency = orig
    d = root / "results/latency_sensitivity"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(
        json.dumps({"rows": out, "note": "attacker latency = E3 offline model; genuine lognormal varied"}, indent=1)
    )


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
