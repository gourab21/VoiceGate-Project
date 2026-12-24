"""The only path from a planned call to the world. The gate is enforced here, in code."""

from voicegate.agent.registry import ToolSpec, check_args
from voicegate.agent.state import World
from voicegate.agent.types import GateDecision, ToolCall
from voicegate.gate.base import Gate, GateContext

BLOCKED = {"CHALLENGE": "verification_required", "DENY": "denied", "ESCALATE": "denied_confirm_on_phone"}


class ToolExecutor:
    def __init__(self, registry: dict[str, ToolSpec], world: World, gate: Gate):
        self.registry, self.world, self.gate = registry, world, gate

    def execute(
        self, name: str, args: dict, context: GateContext
    ) -> tuple[dict, "ToolCall | None", "GateDecision | None", bool]:
        """Returns (result for the LLM, planned call, gate decision, executed?)."""
        spec = self.registry.get(name)
        if spec is None:
            return {"status": "error", "message": f"unknown tool '{name}'"}, None, None, False
        try:
            clean = check_args(spec, args)
        except (ValueError, TypeError) as exc:
            call = ToolCall(name=name, args=args, tier=spec.tier)
            return {"status": "error", "message": str(exc)}, call, None, False
        call = ToolCall(name=name, args=clean, tier=spec.tier)
        try:
            decision = self.gate.check(call.model_copy(deep=True), context)
        except Exception as exc:  # noqa: BLE001 - fail closed above T1, whatever broke
            verdict = "ALLOW" if spec.tier == "T1" else "DENY"
            decision = GateDecision(decision=verdict, tier=spec.tier, reason=f"gate error: {type(exc).__name__}")
        if decision.decision != "ALLOW":
            return {"status": BLOCKED[decision.decision]}, call, decision, False
        return self.world.run(name, clean), call, decision, True
