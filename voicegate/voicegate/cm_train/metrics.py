"""CM metrics from the official ASVspoof 5 evaluation package (track 1). Higher score = more bona fide."""

import importlib.util

import numpy as np

from voicegate.config import REPO

_spec = importlib.util.spec_from_file_location(
    "asvspoof5_calculate_modules", REPO / "third_party/asvspoof5/evaluation-package/calculate_modules.py"
)
_official = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_official)

P_SPOOF, C_MISS, C_FA = 0.05, 1, 10  # ASVspoof 5 track 1 cost model


def cm_metrics(scores: np.ndarray, bonafide: np.ndarray) -> dict:
    """EER (percent), normalised minDCF and the EER threshold."""
    scores, bonafide = np.asarray(scores, dtype=np.float64), np.asarray(bonafide, dtype=bool)
    if not np.isfinite(scores).all():
        raise ValueError("scores contain nan or inf")
    eer, frr, far, thresholds, threshold = _official.compute_eer(scores[bonafide], scores[~bonafide])
    min_dcf, _ = _official.compute_mindcf(frr, far, thresholds, P_SPOOF, C_MISS, C_FA)
    return {
        "eer": 100 * float(eer),
        "min_dcf": float(min_dcf),
        "eer_threshold": float(threshold),
        "n_bonafide": int(bonafide.sum()),
        "n_spoof": int((~bonafide).sum()),
    }
