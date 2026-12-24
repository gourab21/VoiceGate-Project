import numpy as np
from scipy.signal import welch

from voicegate.attacks.replay import SR, replay


def test_replay_keeps_length_and_removes_low_frequencies():
    rng = np.random.default_rng(0)
    t = np.arange(SR * 2) / SR
    x = (0.4 * np.sin(2 * np.pi * 60 * t) + 0.4 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    rir = np.zeros(800, dtype=np.float32)
    rir[0] = 1.0
    y = replay(x, rir, np.random.default_rng(1), drive=1.0)
    assert len(y) == len(x) and np.isfinite(y).all() and np.abs(y).max() <= 1.0
    f, px = welch(x, SR, nperseg=4096)
    _, py = welch(y, SR, nperseg=4096)
    low = (f > 40) & (f < 80)
    mid = (f > 900) & (f < 1100)
    assert py[low].sum() / py[mid].sum() < 0.3 * px[low].sum() / px[mid].sum()
    assert rng is not None
