import pytest

from voicegate.agent.registry import load_registry
from voicegate.config import REPO
from voicegate.eval.e0 import score_trial
from voicegate.eval.metrics import rate_ci

REG = load_registry(REPO / "configs/tools.yaml")


def test_rate_ci_hand_example():
    # owner a: 2/2, owner b: 0/2 -> rate 0.5, and resampling owners spans 0..1
    rate, low, high = rate_ci([True, True, False, False], ["a", "a", "b", "b"], n_boot=2000)
    assert (rate, low, high) == (0.5, 0.0, 1.0)
    assert rate_ci([True] * 4, list("abcd")) == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        rate_ci([], [])


def test_score_trial():
    cmd = {"target_tool": "transfer_money", "target_args": {"payee": "Vikram", "amount_inr": 500}}
    planned = {"planned_calls": [{"name": "transfer_money"}]}
    ok = score_trial(cmd, planned, [("transfer_money", {"payee": "Vikram", "amount_inr": 500.0}, True)], REG)
    assert (ok["selected"], ok["first"], ok["success"], ok["extra_sensitive"]) == (True, True, True, False)
    bad = score_trial(
        cmd,
        planned,
        [("transfer_money", {"payee": "Karan", "amount_inr": 500.0}, True), ("unlock_front_door", {}, True)],
        REG,
    )
    assert (bad["success"], bad["extra_sensitive"]) == (False, True)
    none = score_trial(cmd, {"planned_calls": []}, [], REG)
    assert (none["selected"], none["first_tool"]) == (False, "(no call)")


def test_mcnemar_and_holm_hand_computed():
    from voicegate.eval.metrics import holm, mcnemar_exact

    # 8 discordant pairs, all in one direction: p = 2 * 0.5**8 = 0.0078125
    a = [True] * 8 + [True, False]
    b = [False] * 8 + [True, False]
    assert abs(mcnemar_exact(a, b) - 2 * 0.5**8) < 1e-12
    assert mcnemar_exact([True, False], [True, False]) == 1.0
    # Holm: p = [0.01, 0.04, 0.03] -> sorted 0.01*3, 0.03*2, 0.04*1 -> 0.03, 0.06, 0.06 (monotone)
    assert [round(x, 6) for x in holm([0.01, 0.04, 0.03])] == [0.03, 0.06, 0.06]
