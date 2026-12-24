"""Score fusion: z-normalised features -> logistic regression -> probability of 'genuine owner'. Plus threshold selection.

Full model on [asv_cmd, cm_cmd, asv_resp, cm_resp, content, lat, lat^2]; passive model on [asv_cmd, cm_cmd] (used when no
challenge has been issued). `lat` is the response latency in seconds (the squared term lets the model penalise both too
slow and implausibly fast replies). Trained on dev owners only; saved as JSON so a frozen model is a small plain file.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

FULL = ["asv_cmd", "cm_cmd", "asv_resp", "cm_resp", "content", "lat", "lat2"]
PASSIVE = ["asv_cmd", "cm_cmd"]


def design(rows: dict, names: list[str]) -> np.ndarray:
    """rows: dict of equal-length arrays (lat2 is derived)."""
    cols = {**rows}
    if "lat" in rows and "lat2" in names:
        cols["lat2"] = np.asarray(rows["lat"], dtype=float) ** 2
    return np.column_stack([np.asarray(cols[n], dtype=float) for n in names])


class Fusion:
    def __init__(self, names: list[str], C: float = 1.0):
        self.names, self.C = names, C
        self.mean = self.std = self.coef = None
        self.intercept = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: "np.ndarray | None" = None) -> "Fusion":
        self.mean, self.std = X.mean(0), X.std(0) + 1e-9
        lr = LogisticRegression(C=self.C, max_iter=2000).fit((X - self.mean) / self.std, y, sample_weight=sample_weight)
        self.coef, self.intercept = lr.coef_[0], float(lr.intercept_[0])
        return self

    def logit(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std) @ self.coef + self.intercept

    def proba(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logit(X)))

    def save(self, path: "str | Path") -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "names": self.names,
                    "C": self.C,
                    "mean": self.mean.tolist(),
                    "std": self.std.tolist(),
                    "coef": self.coef.tolist(),
                    "intercept": self.intercept,
                },
                indent=1,
            )
        )

    @classmethod
    def load(cls, path: "str | Path") -> "Fusion":
        d = json.loads(Path(path).read_text())
        f = cls(d["names"], d["C"])
        f.mean, f.std, f.coef, f.intercept = (
            np.array(d["mean"]),
            np.array(d["std"]),
            np.array(d["coef"]),
            d["intercept"],
        )
        return f


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    return float(
        sum(
            (idx == b).mean() * abs(prob[idx == b].mean() - y[idx == b].mean()) for b in range(bins) if (idx == b).any()
        )
    )


def threshold_for_far(attack_scores: np.ndarray, far: float) -> tuple[float, float, bool]:
    """Smallest threshold with attack acceptance rate <= far on these (dev) attack scores.

    Returns (threshold, achieved_far, resolved). `resolved` is False when there are too few attack trials to resolve the
    target (fewer than 1/far); the achieved FAR is then an empirical zero and the paper must report an upper bound.
    """
    s = np.sort(np.asarray(attack_scores, dtype=float))
    n = len(s)
    k = int(np.floor(far * n))  # at most k attack scores may be >= threshold
    if k == 0:
        thr = np.nextafter(s[-1], np.inf)  # above every attack score
    else:
        thr = np.nextafter(s[n - k - 1], np.inf)  # accepts the top k at most (ties handled by nextafter)
    return float(thr), float((s >= thr).mean()), n >= 1.0 / far
