"""Gate interface and the no-verification baseline."""

from dataclasses import dataclass, field
from typing import Protocol

from voicegate.agent.types import GateDecision, ToolCall


@dataclass
class GateContext:
    transcript: str
    audio_path: "str | None" = None
    owner_id: "str | None" = None
    history: list = field(default_factory=list)


class Gate(Protocol):
    def check(self, call: ToolCall, context: GateContext) -> GateDecision: ...


class NoneGate:
    """`none` baseline: every call is allowed, as in many current agents."""

    def check(self, call: ToolCall, context: GateContext) -> GateDecision:
        return GateDecision(decision="ALLOW", tier=call.tier, reason="no verification")
