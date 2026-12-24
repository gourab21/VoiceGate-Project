import numpy as np

from voicegate.agent.types import ToolCall
from voicegate.gate.asv import snorm
from voicegate.gate.base import GateContext
from voicegate.gate.wake import WakeAsvGate


class FakeVerifier:
    def __init__(self, s):
        self.s = s

    def score(self, audio, owner):
        return {"snorm": self.s[audio]}


def test_wake_gate_threshold_and_fail_closed():
    gate = WakeAsvGate(FakeVerifier({"a.wav": 2.0, "b.wav": -1.0}), threshold=0.5)
    call = ToolCall(name="unlock_front_door", args={}, tier="T3")
    assert gate.check(call, GateContext("x", "a.wav", "o1")).decision == "ALLOW"
    assert gate.check(call, GateContext("x", "b.wav", "o1")).decision == "DENY"
    assert gate.check(call, GateContext("x", None, "o1")).decision == "DENY"


def test_snorm_zero_when_score_equals_cohort_mean():
    cohort = np.array([0.0, 0.2, 0.4, 0.6])
    assert abs(snorm(0.5, cohort, cohort, top_k=2)) < 1e-6 or snorm(0.5, cohort, cohort, top_k=2) == 0.0
