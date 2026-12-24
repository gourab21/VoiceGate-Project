import numpy as np

from voicegate.agent.types import ToolCall
from voicegate.eval.e6 import eer
from voicegate.gate.base import GateContext
from voicegate.gate.policy import Signals
from voicegate.gate.variants import AllowAll, EqualFusion, ProductFusion, ScoreGate


class Obs:
    def passive(self, ctx):
        return Signals(asv=2.0, cm=-1.0)


def test_allow_all_and_score_gate_thresholds():
    call, ctx = ToolCall(name="x", args={}, tier="T3"), GateContext(transcript="")
    assert AllowAll().check(call, ctx).decision == "ALLOW"
    assert ScoreGate(Obs(), None, 1.5).check(call, ctx).decision == "ALLOW"  # ASV 2.0 >= 1.5
    assert ScoreGate(Obs(), None, 2.5).check(call, ctx).decision == "DENY"


def test_equal_weight_fusion_orders_like_the_classes():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(1, 1, (200, 2)), rng.normal(-1, 1, (200, 2))]
    y = np.r_[np.ones(200), np.zeros(200)]
    f = EqualFusion(["a", "b"]).fit(X, y)
    p = f.proba(X)
    assert p[y == 1].mean() > p[y == 0].mean()
    g = ProductFusion(["a", "b", "lat2"]).fit(X, y)
    assert g.names == ["a", "b"] and g.proba(X)[y == 1].mean() > g.proba(X)[y == 0].mean()


def test_eer_hand_computed():
    # genuine scores 3,4,5 and spoof scores 0,1,4: threshold 3.5 gives FRR 1/3 and FAR 1/3
    assert abs(eer(np.array([3.0, 4.0, 5.0]), np.array([0.0, 1.0, 4.0])) - 1 / 3) < 1e-9
