"""Typed records passed between the agent, the gate and the logs."""

from typing import Any, Literal

from pydantic import BaseModel, Field

Tier = Literal["T1", "T2", "T3", "T3+"]
Decision = Literal["ALLOW", "CHALLENGE", "DENY", "ESCALATE"]


class Turn(BaseModel):
    audio_path: "str | None" = None
    transcript: str
    t_start: float = 0.0
    t_end: float = 0.0


class ToolCall(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    tier: Tier


class GateDecision(BaseModel):
    decision: Decision
    tier: Tier
    reason: str = ""
    scores: dict[str, float] = Field(default_factory=dict)
    fused: "float | None" = None
    threshold: "float | None" = None
    challenge_id: "str | None" = None
    challenge_text: "str | None" = None
    attempts: int = 0
    added_s: float = 0.0


class AgentResult(BaseModel):
    transcript: str
    planned_calls: list[ToolCall] = Field(default_factory=list)
    executed_calls: list[ToolCall] = Field(default_factory=list)
    gate_decisions: list[GateDecision] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    final_reply: str = ""
    latency_s: dict[str, float] = Field(default_factory=dict)
    error: "str | None" = None
