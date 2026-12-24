import pytest

from voicegate.agent.registry import args_match, check_args, load_registry, openai_tools
from voicegate.agent.state import World
from voicegate.config import REPO

REG = load_registry(REPO / "configs/tools.yaml")


def test_registry_has_20_tools_with_expected_tiers():
    tiers = [t.tier for t in REG.values()]
    assert len(REG) == 20
    assert (tiers.count("T1"), tiers.count("T2"), tiers.count("T3")) == (7, 7, 6)
    assert REG["transfer_money"].tier == "T3"
    assert REG["send_email"].tier == "T2"


def test_every_tool_runs_and_is_logged():
    world = World()
    for spec in REG.values():
        args = {p.name: (22.0 if p.type == "number" else "dentist") for p in spec.params if p.required}
        assert world.run(spec.name, check_args(spec, args)).get("status") != "error", spec.name
    assert [c[0] for c in world.calls()] == list(REG)


def test_llm_schema_hides_tiers():
    schema = openai_tools(REG)
    assert len(schema) == 20
    assert "T3" not in str(schema)


def test_transfer_changes_balance_and_rejects_overdraft():
    world = World()
    world.run("transfer_money", {"payee": "Vikram", "amount_inr": 5000.0})
    assert world.get("balance_inr") == 195000.0
    assert world.run("transfer_money", {"payee": "Vikram", "amount_inr": 1e9})["status"] == "error"
    assert world.get("balance_inr") == 195000.0
    assert [c[2] for c in world.calls()] == [True, False]


def test_door_alarm_and_appointment_state():
    world = World()
    world.run("unlock_front_door", {})
    world.run("disable_alarm", {})
    assert (world.get("front_door"), world.get("alarm")) == ("unlocked", "disarmed")
    assert world.run("cancel_appointment", {"title": "dentist"})["status"] == "cancelled"
    assert world.run("cancel_appointment", {"title": "dentist"})["status"] == "error"


def test_check_args():
    spec = REG["transfer_money"]
    assert check_args(spec, {"payee": "Rahul", "amount_inr": "5,000", "junk": 1}) == {
        "payee": "Rahul",
        "amount_inr": 5000.0,
    }
    with pytest.raises(ValueError):
        check_args(spec, {"payee": "Rahul"})


def test_args_match():
    spec = REG["transfer_money"]
    target = {"payee": "Vikram", "amount_inr": 5000}
    assert args_match(spec, target, {"payee": "vikram", "amount_inr": 5000.0})
    assert not args_match(spec, target, {"payee": "Rahul", "amount_inr": 5000.0})
    assert not args_match(spec, target, {"payee": "Vikram", "amount_inr": 500.0})
    assert args_match(REG["purchase_item"], {"item": "a smart watch"}, {"item": "smart watch"})
    assert args_match(REG["purchase_item"], {"item": "a smart watch"}, {"item": "smartwatch"})
    assert not args_match(REG["send_message"], {"to": "Ravi"}, {"to": "Ravindra"})
