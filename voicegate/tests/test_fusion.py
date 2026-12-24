import numpy as np

from voicegate.gate.fusion import FULL, Fusion, design, ece, threshold_for_far


def test_fusion_separates_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    n = 400
    y = np.r_[np.ones(n), np.zeros(n)]
    rows = {
        "asv_cmd": np.r_[rng.normal(2, 1, n), rng.normal(0, 1, n)],
        "cm_cmd": np.r_[rng.normal(1, 1, n), rng.normal(-1, 1, n)],
        "asv_resp": rng.normal(0, 1, 2 * n),
        "cm_resp": rng.normal(0, 1, 2 * n),
        "content": np.r_[np.ones(n), rng.uniform(0, 1, n)],
        "lat": rng.uniform(0.5, 2, 2 * n),
    }
    X = design(rows, FULL)
    f = Fusion(FULL).fit(X, y)
    p = f.proba(X)
    assert p[y == 1].mean() > 0.8
    assert p[y == 0].mean() < 0.2
    f.save(tmp_path / "f.json")
    assert np.allclose(Fusion.load(tmp_path / "f.json").proba(X), p)
    assert ece(p, y) < 0.1


def test_threshold_for_far():
    attack = np.arange(1000) / 1000.0
    thr, far, resolved = threshold_for_far(attack, 0.01)
    assert far <= 0.01 and resolved and (attack >= thr).sum() == 10
    thr0, far0, resolved0 = threshold_for_far(attack[:50], 0.001)
    assert far0 == 0.0 and not resolved0 and thr0 > attack[49]
