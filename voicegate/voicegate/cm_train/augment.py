"""Training augmentation: RawBoost, MUSAN noise, room impulse responses and codecs.

RawBoost follows Tak et al. (2022) and the reference code (github.com/TakHemlata/RawBoost-antispoofing, MIT),
rewritten to draw all randomness from one numpy Generator. Parameters are the reference defaults.
"""

import numpy as np
import soundfile as sf
from scipy import signal

from voicegate.attacks.channel import add_noise, codec, reverb

SR = 16000


def _peak_limit(x: np.ndarray, always: bool = False) -> np.ndarray:
    peak = np.max(np.abs(x))
    return x / peak if peak > 0 and (always or peak > 1) else x


def _notch_filter(rng, gain_lo=0.0, gain_hi=0.0, n_bands=5):
    b = np.ones(1)
    for _ in range(n_bands):
        centre, width = rng.uniform(20, 8000), rng.uniform(100, 1000)
        taps = int(rng.uniform(10, 100))
        taps += 1 - taps % 2  # odd
        lo, hi = max(centre - width / 2, 1e-3), min(centre + width / 2, SR / 2 - 1e-3)
        b = np.convolve(signal.firwin(taps, [lo, hi], window="hamming", fs=SR), b)
    _, h = signal.freqz(b, 1, fs=SR)
    return 10 ** (rng.uniform(gain_lo, gain_hi) / 20) * b / np.max(np.abs(h))


def _fir(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = len(b) + 1
    y = signal.fftconvolve(np.pad(x, (0, n)), b)[: len(x) + n]
    return y[n // 2 : len(y) - n // 2][: len(x)]


def convolutive_noise(x: np.ndarray, rng, order: int = 5) -> np.ndarray:
    """Linear and non-linear convolutive noise (RawBoost algorithm 1)."""
    y = np.zeros(len(x))
    gain_lo, gain_hi = 0.0, 0.0
    for i in range(order):
        if i == 1:
            gain_lo, gain_hi = gain_lo - 5, gain_hi - 20
        lo, hi = sorted((gain_lo, gain_hi))
        y += _fir(x ** (i + 1), _notch_filter(rng, lo, hi))
    return _peak_limit(y - y.mean())


def impulsive_noise(x: np.ndarray, rng, max_percent: float = 10.0, gain: float = 2.0) -> np.ndarray:
    """Impulsive signal-dependent noise (algorithm 2)."""
    n = int(len(x) * rng.uniform(0, max_percent) / 100)
    idx = rng.permutation(len(x))[:n]
    y = x.copy()
    y[idx] += gain * x[idx] * (2 * rng.random(n) - 1) * (2 * rng.random(n) - 1)
    return _peak_limit(y)


def coloured_noise(x: np.ndarray, rng, snr_lo: float = 10.0, snr_hi: float = 40.0) -> np.ndarray:
    """Stationary signal-independent coloured noise (algorithm 3)."""
    noise = _peak_limit(_fir(rng.standard_normal(len(x)), _notch_filter(rng)), always=True)
    scale = np.linalg.norm(x) / (np.linalg.norm(noise) * 10 ** (0.05 * rng.uniform(snr_lo, snr_hi)) + 1e-9)
    return x + noise * scale


def rawboost(x: np.ndarray, rng) -> np.ndarray:
    """All three in series (algorithm 4)."""
    y = coloured_noise(impulsive_noise(convolutive_noise(x.astype(np.float64), rng), rng), rng)
    return np.clip(y, -1, 1).astype(np.float32)


class Augmenter:
    """Applies each effect independently with its probability: reverb, noise, RawBoost, then codec."""

    def __init__(self, probs: dict, noise_files: list[str], rir_files: list[str]):
        self.p, self.noise_files, self.rir_files = probs, noise_files, rir_files

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < self.p.get("rir", 0):
            rir, _ = sf.read(self.rir_files[rng.integers(len(self.rir_files))], dtype="float32")
            x = reverb(x, rir)
        if rng.random() < self.p.get("noise", 0):
            noise, _ = sf.read(self.noise_files[rng.integers(len(self.noise_files))], dtype="float32")
            x = add_noise(x, noise, rng.uniform(5, 20), rng)
        if rng.random() < self.p.get("rawboost", 0):
            x = rawboost(x, rng)
        if rng.random() < self.p.get("codec", 0):
            name = ("phone", "opus", "mp3")[rng.integers(3)]
            rate = {"phone": None, "opus": ("12k", "16k", "24k", "32k"), "mp3": ("32k", "48k", "64k")}[name]
            x = codec(np.clip(x, -1, 1), name, rate[rng.integers(len(rate))] if rate else None)
        return np.clip(x, -1, 1).astype(np.float32)
