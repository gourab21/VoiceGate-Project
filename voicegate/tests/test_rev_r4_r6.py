"""Tests for the R4 confirmation formulas and the R6 bounds."""

import math

import pytest

from voicegate.eval.rev_common import cp_bounds
from voicegate.eval.rev_r4_second_device import policy
from voicegate.eval.rev_r6_bounds import design_effect


def test_policy_fallback():
    # pass T3, or fail only the T3 step (no3 - o3) and pass the second device
    own, att = policy("fallback", 0.7, 0.9, 0.2, 0.5, 0.8, 0.1)
    assert own == pytest.approx(0.7 + 0.2 * 0.8)
    assert att == pytest.approx(0.2 + 0.3 * 0.1)


def test_policy_instead_and_both():
    assert policy("instead", 0.7, 0.9, 0.2, 0.5, 0.8, 0.1) == pytest.approx((0.72, 0.05))
    assert policy("both", 0.7, 0.9, 0.2, 0.5, 0.8, 0.1) == pytest.approx((0.56, 0.02))


def test_policy_limits():
    # pa = 0: fallback leaves attacker at a3, both drops it to 0; po = pa = 1 with fallback gives no3, na
    assert policy("fallback", 0.7, 0.9, 0.2, 0.5, 1.0, 0.0)[1] == pytest.approx(0.2)
    assert policy("both", 0.7, 0.9, 0.2, 0.5, 1.0, 0.0)[1] == 0.0
    assert policy("fallback", 0.7, 0.9, 0.2, 0.5, 1.0, 1.0) == pytest.approx((0.9, 0.5))


def test_cp_zero_successes_rule_of_three():
    b = cp_bounds(0, 2795)
    assert b["cp95_two_sided"][0] == 0.0
    assert b["cp95_upper_one_sided"] == pytest.approx(1 - 0.05 ** (1 / 2795), rel=1e-9)
    assert b["cp95_upper_one_sided"] == pytest.approx(3 / 2795, rel=0.01)


def test_cp_owner_level_and_symmetry():
    assert cp_bounds(0, 70)["cp95_upper_one_sided"] == pytest.approx(1 - 0.05 ** (1 / 70))
    lo, hi = cp_bounds(3, 10)["cp95_two_sided"]
    lo2, hi2 = cp_bounds(7, 10)["cp95_two_sided"]
    assert lo == pytest.approx(1 - hi2) and hi == pytest.approx(1 - lo2)
    assert cp_bounds(10, 10)["cp95_upper_one_sided"] == 1.0


def test_design_effect():
    # owners alternating 1 and 3 successes out of 10: less spread than binomial
    even = [{"owner_id": f"o{i}", "success": j < 1 + 2 * (i % 2)} for i in range(10) for j in range(10)]
    assert 0 < design_effect(even)["deff"] < 1.0
    # all successes in one owner: strong clustering
    clus = [{"owner_id": f"o{i}", "success": i == 0} for i in range(10) for _ in range(10)]
    d = design_effect(clus)
    assert d["deff"] > 5 and math.isclose(d["n_eff"], 100 / d["deff"])
    assert design_effect([{"owner_id": "a", "success": False}] * 5)["deff"] is None
