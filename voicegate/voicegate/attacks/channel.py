"""Channel effects on 16 kHz float32 mono audio: codecs (via ffmpeg), additive noise and reverberation.

The same functions serve CM training augmentation and the channel experiments. Output length equals input length.
"""

import subprocess

import numpy as np
from scipy.signal import fftconvolve

SR = 16000
CODECS = {  # name: (encoder args, container, decoder input args)
    "phone": (["-ar", "8000", "-c:a", "pcm_mulaw"], "mulaw", ["-f", "mulaw", "-ar", "8000", "-ac", "1"]),
    "opus": (["-c:a", "libopus", "-b:a", "16k"], "ogg", []),
    "mp3": (["-c:a", "libmp3lame", "-b:a", "32k"], "mp3", []),
}
_FFMPEG = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1"]
_RAW = ["-f", "f32le", "-ar", str(SR), "-ac", "1"]


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def codec(x: np.ndarray, name: str, bitrate: "str | None" = None) -> np.ndarray:
    """Encode and decode again (G.711 mu-law at 8 kHz, Opus or MP3)."""
    enc, fmt, dec = CODECS[name]
    if bitrate:
        enc = [*enc[:-1], bitrate]
    packed = subprocess.run(
        [*_FFMPEG, *_RAW, "-i", "pipe:0", *enc, "-f", fmt, "pipe:1"],
        input=x.astype(np.float32).tobytes(),
        capture_output=True,
        check=True,
    ).stdout
    out = subprocess.run(
        [*_FFMPEG, *dec, "-i", "pipe:0", *_RAW, "pipe:1"], input=packed, capture_output=True, check=True
    ).stdout
    return _fit(np.frombuffer(out, dtype=np.float32).copy(), len(x))


def add_noise(x: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Mix a random stretch of `noise` into `x` at the given signal-to-noise ratio."""
    if len(noise) < len(x):
        noise = np.tile(noise, len(x) // len(noise) + 1)
    start = rng.integers(0, len(noise) - len(x) + 1)
    noise = noise[start : start + len(x)]
    p_x, p_n = np.mean(x**2), np.mean(noise**2)
    if p_x <= 0 or p_n <= 0:
        return x
    return (x + noise * np.sqrt(p_x / (p_n * 10 ** (snr_db / 10)))).astype(np.float32)


def reverb(x: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Convolve with a room impulse response, keeping the direct path aligned and the level unchanged."""
    if rir.ndim > 1:
        rir = rir[:, 0]
    peak = int(np.argmax(np.abs(rir)))
    y = fftconvolve(x, rir)[peak : peak + len(x)]
    y = _fit(y, len(x))
    rms_x, rms_y = np.sqrt(np.mean(x**2)), np.sqrt(np.mean(y**2))
    return (y * (rms_x / rms_y) if rms_y > 0 else y).astype(np.float32)
