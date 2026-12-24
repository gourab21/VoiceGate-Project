"""Datasets for CM training (random 4 s crops) and scoring (4 s windows over the whole utterance)."""

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler

from voicegate.config import project_root

N_SAMPLES = 64600  # about 4 s, the AASIST input length


def read_audio(path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if sr != 16000:
        raise ValueError(f"{path}: expected 16 kHz, got {sr}")
    return x.mean(axis=1) if x.ndim > 1 else x


def repeat_pad(x: np.ndarray, n: int = N_SAMPLES) -> np.ndarray:
    return x if len(x) >= n else np.tile(x, n // max(len(x), 1) + 1)[:n]


def random_crop(x: np.ndarray, rng, n: int = N_SAMPLES) -> np.ndarray:
    x = repeat_pad(x, n)
    start = rng.integers(0, len(x) - n + 1)
    return x[start : start + n]


def windows(x: np.ndarray, n: int = N_SAMPLES, max_windows: int = 8) -> np.ndarray:
    """(k, n) consecutive windows covering the utterance; the last one is aligned to the end."""
    x = repeat_pad(x, n)
    starts = list(range(0, len(x) - n + 1, n))
    if starts[-1] + n < len(x):
        starts.append(len(x) - n)
    return np.stack([x[s : s + n] for s in starts[:max_windows]])


def load_manifest(name: str, split: "str | None" = None) -> pd.DataFrame:
    df = pd.read_csv(project_root() / f"data/processed/{name}/manifest.csv", low_memory=False)
    return df[df.split == split].reset_index(drop=True) if split else df


class TrainSet(Dataset):
    """Items are (waveform, label) with label 1 = bona fide. Randomness depends only on (seed, epoch, index)."""

    def __init__(self, df: pd.DataFrame, augment=None, seed: int = 0):
        root = project_root()
        self.paths = [str(root / p) for p in df.path]
        self.labels = (df.label == "bonafide").to_numpy(np.int64)
        self.augment, self.seed = augment, seed

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, key: tuple[int, int]):
        epoch, i = key
        rng = np.random.default_rng((self.seed, epoch, i))
        x = random_crop(read_audio(self.paths[i]), rng)
        if self.augment:
            x = self.augment(x, rng)
        return torch.from_numpy(np.ascontiguousarray(x)), int(self.labels[i])


class EpochSampler(Sampler):
    """Shuffled batches of (epoch, index) keys that can restart in the middle of an epoch."""

    def __init__(self, n: int, batch: int, epoch: int, seed: int = 0, skip: int = 0, limit: "int | None" = None):
        order = np.random.default_rng((seed, epoch)).permutation(n)[:limit]
        self.batches = [
            [(epoch, int(i)) for i in order[s : s + batch]] for s in range(0, len(order) - batch + 1, batch)
        ]
        self.skip = skip

    def __iter__(self):
        return iter(self.batches[self.skip :])

    def __len__(self) -> int:
        return len(self.batches) - self.skip


class ScoreSet(Dataset):
    def __init__(self, paths: list[str], transform=None):
        self.paths, self.transform = paths, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        x = read_audio(self.paths[i])
        if self.transform:
            x = self.transform(x, i)
        return i, torch.from_numpy(np.ascontiguousarray(windows(x)))


def collate_windows(items):
    idx = [i for i, _ in items]
    counts = [len(w) for _, w in items]
    return idx, counts, torch.cat([w for _, w in items])
