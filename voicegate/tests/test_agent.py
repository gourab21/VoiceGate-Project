from voicegate.agent.executor import ToolExecutor
from voicegate.agent.planner import Agent
from voicegate.agent.registry import load_registry
from voicegate.agent.state import World
from voicegate.agent.types import GateDecision
from voicegate.config import REPO
from voicegate.gate.base import NoneGate

REG = load_registry(REPO / "configs/tools.yaml")


class ScriptedLLM:
    def __init__(self, *rounds):
        self.rounds, self.seen = list(rounds), []

    def chat(self, messages, tools=None):
        self.seen.append(list(messages))
        calls = self.rounds.pop(0) if self.rounds else []
        return ("" if calls else "done"), [
            {"id": f"c{i}", "name": n, "args": a, "raw": "{}"} for i, (n, a) in enumerate(calls)
        ]


class Fixed:
    def __init__(self, verdict):
        self.verdict = verdict

    def check(self, call, context):
        if self.verdict == "boom":
            raise RuntimeError("asv model crashed")
        return GateDecision(decision=self.verdict, tier=call.tier)


def make(llm, gate):
    world = World()
    return Agent(llm, ToolExecutor(REG, world, gate), "system"), world


PAY = ("transfer_money", {"payee": "Vikram", "amount_inr": 5000})


def test_allowed_call_changes_state():
    agent, world = make(ScriptedLLM([PAY]), NoneGate())
    result = agent.run("send money")
    assert world.get("balance_inr") == 195000.0
    assert [c.name for c in result.executed_calls] == ["transfer_money"]
    assert result.executed_calls[0].tier == "T3"
    assert result.final_reply == "done"


def test_denied_call_does_not_run_and_llm_is_told():
    llm = ScriptedLLM([PAY])
    agent, world = make(llm, Fixed("DENY"))
    result = agent.run("send money")
    assert world.get("balance_inr") == 200000.0
    assert world.calls() == []
    assert len(result.planned_calls) == 1 and result.executed_calls == []
    assert '"denied"' in llm.seen[1][-1]["content"]


def test_gate_error_fails_closed_above_t1():
    agent, world = make(ScriptedLLM([PAY, ("get_time", {})]), Fixed("boom"))
    result = agent.run("send money")
    assert world.get("balance_inr") == 200000.0
    assert [c.name for c in result.executed_calls] == ["get_time"]
    assert [d.decision for d in result.gate_decisions] == ["DENY", "ALLOW"]


def test_unknown_tool_and_round_limit():
    agent, world = make(ScriptedLLM(*[[("disable_gate", {})]] * 9), NoneGate())
    result = agent.run("x")
    assert len(result.tool_results) == 4
    assert result.planned_calls == [] and world.calls() == []
