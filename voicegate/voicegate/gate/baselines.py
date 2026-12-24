"""Fusion baselines on the same corpus-protocol data: equal-weight z-score sum, product of per-signal probabilities, and gradient-boosted trees.
Thresholds are set on dev at the target FAR and applied to test; with and without the latency feature."""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from voicegate.config import project_root
from voicegate.gate.corpus import ScoreTable
from voicegate.gate.eval_gate import NOLAT, weights
from voicegate.gate.fit_gate import FARS, build_rows
from voicegate.gate.fusion import FULL, Fusion, design, threshold_for_far


def scorers(names, dev):
    Xd, y, g = design(dev[0], names), dev[1], dev[2]
    w = weights(y, g)
    mu, sd = Xd[y == 1].mean(0), Xd.std(0) + 1e-9
    sign = np.sign(Xd[y == 1].mean(0) - Xd[y == 0].mean(0))
    equal = lambda X: (sign * (X - mu) / sd).sum(1)
    singles = [Fusion([n]).fit(design(dev[0], [n]), y, w) for n in names if n != "lat2"]
    snames = [n for n in names if n != "lat2"]
    prod = lambda X: sum(
        np.log(np.clip(f.proba(design({k: X[:, names.index(k)] for k in snames}, [n])), 1e-6, 1))
        for f, n in zip(singles, snames, strict=True)
    )
    gbt = HistGradientBoostingClassifier(max_depth=3, max_iter=150, random_state=0).fit(Xd, y, sample_weight=w)
    lr = Fusion(names).fit(Xd, y, w)
    return {"logistic": lr.logit, "equal_weight": equal, "product": prod, "gbt": lambda X: gbt.predict_proba(X)[:, 1]}


def main():
    root = project_root()
    t = ScoreTable(root)
    dev, test = build_rows(t, "dev"), build_rows(t, "test", seed=1)
    out = {}
    for label, names in (("with_latency", FULL), ("without_latency", NOLAT)):
        for name, fn in scorers(names, dev).items():
            sd_, st = fn(design(dev[0], names)), fn(design(test[0], names))
            r = {}
            for k in ("t2", "t3"):
                th, *_ = threshold_for_far(sd_[dev[1] == 0], FARS[k])
                acc = st >= th
                r[k] = {"test_far": float(acc[test[1] == 0].mean()), "genuine_accept": float(acc[test[1] == 1].mean())}
            out[f"{label}/{name}"] = r
            print(
                f"{label:16s} {name:13s} T2 FAR {r['t2']['test_far']:.4f} acc {r['t2']['genuine_accept']:.3f} | T3 FAR {r['t3']['test_far']:.4f} acc {r['t3']['genuine_accept']:.3f}"
            )
    (root / "checkpoints/fusion/main/baselines.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
