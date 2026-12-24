"""Evaluate the frozen fusion/thresholds on the TEST owners (corpus protocol), with and without the latency feature.

Usage: python -m voicegate.gate.eval_gate [--fit checkpoints/fusion/main]
The no-latency variant is fitted on dev with the same recipe and its thresholds are chosen on dev at the same target FARs.
"""

import argparse
import json

import numpy as np

from voicegate.config import project_root
from voicegate.gate.corpus import ScoreTable
from voicegate.gate.fit_gate import FARS, build_rows
from voicegate.gate.fusion import FULL, PASSIVE, Fusion, design, threshold_for_far

NOLAT = [n for n in FULL if not n.startswith("lat")]


def weights(y, group):
    ng = len(np.unique(group[y == 0]))
    w = np.where(y == 1, 0.5 / (y == 1).sum(), 0.0)
    for g in np.unique(group[y == 0]):
        w[group == g] = 0.5 / ng / (group == g).sum()
    return w * len(y)


def tier_results(f, names, thr_keys, rows, y, group, dev):
    """thresholds from dev attacks at FARS; report test FAR (overall and per attack group) and genuine acceptance."""
    Xd, Xt = design(dev[0], names), design(rows, names)
    pd_, pt = f.proba(Xd), f.proba(Xt)
    out = {}
    for k in thr_keys:
        th, _, resolved = threshold_for_far(pd_[dev[1] == 0], FARS[k])
        acc = pt >= th
        out[k] = {
            "threshold": th,
            "target_far": FARS[k],
            "resolved_on_dev": resolved,
            "test_far": float(acc[y == 0].mean()),
            "test_genuine_accept": float(acc[y == 1].mean()),
            "far_by_group": {g: float(acc[(group == g)].mean()) for g in np.unique(group[y == 0])},
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="checkpoints/fusion/main")
    a = ap.parse_args()
    root = project_root()
    t = ScoreTable(root)
    dev = build_rows(t, "dev")
    test = build_rows(t, "test", seed=1)
    res = {}
    for label, pas, full in (("with_latency", PASSIVE, FULL), ("without_latency", PASSIVE, NOLAT)):
        r = {}
        for part, names, keys in (("passive", pas, ("t2_pass",)), ("full", full, ("t2", "t3", "t3p"))):
            f = Fusion(names).fit(design(dev[0], names), dev[1], weights(dev[1], dev[2]))
            r[part] = tier_results(f, names, keys, test[0], test[1], test[2], dev)
        res[label] = r
    out = root / a.fit / "test_eval.json"
    out.write_text(json.dumps(res, indent=1))
    for label, r in res.items():
        for part in r.values():
            for k, v in part.items():
                print(
                    f"{label:16s} {k:8s} target {v['target_far']:.4f}  test FAR {v['test_far']:.4f}  genuine accept {v['test_genuine_accept']:.3f}"
                )


if __name__ == "__main__":
    main()
