import numpy as np
import pytest
import torch

from voicegate.attacks.channel import add_noise, codec, reverb
from voicegate.cm_train.augment import rawboost
from voicegate.cm_train.data import N_SAMPLES, EpochSampler, random_crop, windows
from voicegate.cm_train.eval import breakdown
from voicegate.cm_train.metrics import cm_metrics

RNG = np.random.default_rng(0)
TONE = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)


def test_cm_metrics_hand_example():
    # bona fide {3, 1}, spoof {2, 0}: at the threshold between them one of two is wrong on each side -> EER 50 %
    m = cm_metrics(np.array([3, 1, 2, 0]), np.array([1, 1, 0, 0]))
    assert m["eer"] == pytest.approx(50.0)
    perfect = cm_metrics(np.array([5, 6, 1, 2]), np.array([1, 1, 0, 0]))
    assert perfect["eer"] == 0 and perfect["min_dcf"] == 0
    with pytest.raises(ValueError):
        cm_metrics(np.array([np.nan, 1]), np.array([1, 0]))


def test_breakdown_per_attack_uses_all_bonafide():
    import pandas as pd

    df = pd.DataFrame(
        {
            "label": ["bonafide", "bonafide", "spoof", "spoof"],
            "attack_type": [None, None, "A1", "A2"],
            "score": [2.0, 3.0, 0.0, 4.0],
        }
    )
    got = breakdown(df, "attack_type")
    assert got["A1"] == 0 and got["A2"] == 100


def test_crops_and_windows():
    short = np.arange(10, dtype=np.float32)
    assert len(random_crop(short, RNG)) == N_SAMPLES
    w = windows(np.arange(2 * N_SAMPLES + 5, dtype=np.float32))
    assert w.shape == (3, N_SAMPLES) and w[-1, -1] == 2 * N_SAMPLES + 4
    assert windows(short).shape == (1, N_SAMPLES)


def test_sampler_resumes_mid_epoch():
    full = list(EpochSampler(100, 10, epoch=2, seed=1))
    assert len(full) == 10 and len({i for b in full for _, i in b}) == 100
    assert list(EpochSampler(100, 10, epoch=2, seed=1, skip=4)) == full[4:]
    assert list(EpochSampler(100, 10, epoch=3, seed=1)) != full


def test_channels_keep_length_and_snr():
    for name in ("phone", "opus", "mp3"):
        y = codec(TONE, name)
        assert len(y) == len(TONE) and 0.1 < np.sqrt(np.mean(y**2)) < 0.3, name
    noisy = add_noise(TONE, RNG.standard_normal(40000).astype(np.float32), 10.0, RNG)
    assert 10 * np.log10(np.mean(TONE**2) / np.mean((noisy - TONE) ** 2)) == pytest.approx(10.0, abs=0.01)
    impulse = np.zeros(100, dtype=np.float32)
    impulse[7] = 0.5
    assert np.allclose(reverb(TONE, impulse), TONE, atol=1e-4)


def test_rawboost_is_seeded():
    a = rawboost(TONE, np.random.default_rng(3))
    assert np.array_equal(a, rawboost(TONE, np.random.default_rng(3)))
    assert len(a) == len(TONE) and np.isfinite(a).all() and np.abs(a).max() <= 1


def test_backend_shapes():
    from voicegate.cm_train.models import GraphBackend

    assert GraphBackend().eval()(torch.randn(2, 201, 1024)).shape == (2, 2)
