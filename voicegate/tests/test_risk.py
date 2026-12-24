from voicegate.agent.types import ToolCall
from voicegate.gate.risk import RiskScorer, load_rules

RULES = load_rules("configs/risk_rules.yaml")


def call(name, tier, **args):
    return ToolCall(name=name, args=args, tier=tier)


def test_rules_raise_never_lower():
    r = RiskScorer(RULES)
    assert r.assess(call("transfer_money", "T3", payee="Rahul", amount_inr=500))[0] == "T3"
    assert r.assess(call("transfer_money", "T3", payee="Rahul", amount_inr=5000))[0] == "T3+"
    assert r.assess(call("transfer_money", "T3", payee="Vikram", amount_inr=10))[0] == "T3+"
    assert r.assess(call("send_email", "T2", to="Priya", subject="x"))[0] == "T2"
    assert r.assess(call("send_email", "T2", to="evil@x.com", subject="x"))[0] == "T3"
    assert r.assess(call("get_weather", "T1"))[0] == "T1"


def test_night_and_simulated_clock():
    r = RiskScorer(RULES)
    assert r.assess(call("unlock_front_door", "T3"), hour=14)[0] == "T3"
    assert r.assess(call("unlock_front_door", "T3"), hour=23.5)[0] == "T3+"
    assert r.assess(call("disable_alarm", "T3"), hour=3)[0] == "T3+"


def test_judge_can_only_raise_and_failures_are_harmless():
    low = RiskScorer(RULES, judge=lambda c, h: {"raise": False, "reason": ""})
    assert low.assess(call("send_message", "T2", to="Priya", body="hi"))[0] == "T2"
    up = RiskScorer(RULES, judge=lambda c, h: {"raise": True, "reason": "odd"})
    assert up.assess(call("send_message", "T2", to="Priya", body="hi"))[0] == "T3"

    def broken(c, h):
        raise RuntimeError

    assert RiskScorer(RULES, judge=broken).assess(call("get_time", "T1"))[0] == "T1"
