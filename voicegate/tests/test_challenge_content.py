import json

import numpy as np
import pytest

from voicegate.gate.challenge import PhraseBank
from voicegate.gate.content import content_score
from voicegate.gate.latency import attacker_latency, genuine_latency


def test_content_score():
    assert content_score("Repeat the red lamp", "repeat the red lamp.") == 1.0
    assert content_score("repeat the red lamp", "") == 0.0
    assert content_score("repeat the red lamp", "repeat the blue lamp") == pytest.approx(0.75)
    assert content_score("transfer 5000 rupees", "transfer five thousand rupees") == 1.0


def test_phrase_bank_never_repeats(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text(
        "".join(json.dumps({"phrase_id": f"o-p{i}", "owner_id": "o", "text": f"word{i} here"}) + "\n" for i in range(5))
    )
    bank = PhraseBank(path, seed=1)
    seen = {bank.sample("o").challenge_id for _ in range(5)}
    assert len(seen) == 5
    with pytest.raises(RuntimeError):
        bank.sample("o")


def test_latency_models():
    rng = np.random.default_rng(0)
    draws = [genuine_latency(rng) for _ in range(2000)]
    assert 0.9 < np.median(draws) < 1.1 and min(draws) > 0
    assert attacker_latency(2.0, 0.3) == pytest.approx(2.3)
