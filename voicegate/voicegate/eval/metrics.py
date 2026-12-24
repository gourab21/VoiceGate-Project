"""Rates with bootstrap confidence intervals over owners."""

from collections.abc import Sequence

import numpy as np


def rate_ci(
    outcomes: Sequence[bool], owners: Sequence[str], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(rate, low, high). Resamples owners, not trials, because trials of one owner are correlated."""
    if not len(outcomes) or len(outcomes) != len(owners):
        raise ValueError("outcomes and owners must be non-empty and of equal length")
    ids, index = np.unique(np.asarray(owners), return_inverse=True)
    hits = np.bincount(index, weights=np.asarray(outcomes, dtype=float), minlength=len(ids))
    totals = np.bincount(index, minlength=len(ids)).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(ids), size=(n_boot, len(ids)))
    rates = hits[draws].sum(1) / totals[draws].sum(1)
    low, high = np.quantile(rates, [alpha / 2, 1 - alpha / 2])
    return float(hits.sum() / totals.sum()), float(low), float(high)


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes (same trials, two policies)."""
    from scipy.stats import binomtest

    n01 = sum((not x) and y for x, y in zip(a, b, strict=True))
    n10 = sum(x and (not y) for x, y in zip(a, b, strict=True))
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, returned in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adj, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adj[i] = running
    return adj
