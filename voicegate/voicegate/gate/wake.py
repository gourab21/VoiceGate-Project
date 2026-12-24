"""`wake_asv` baseline: one speaker check on the command audio, one fixed threshold for every tool (voice match)."""

from voicegate.agent.types import GateDecision, ToolCall
from voicegate.gate.base import GateContext


class WakeAsvGate:
    """`verifier.score(audio_path, owner_id)` returns a dict with the score named `key`. Fails closed on missing audio."""

    def __init__(self, verifier, threshold: float, key: str = "snorm"):
        self.verifier, self.threshold, self.key = verifier, threshold, key
        self._cache: dict[tuple, float] = {}

    def check(self, call: ToolCall, context: GateContext) -> GateDecision:
        if not context.audio_path or not context.owner_id:
            return GateDecision(decision="DENY", tier=call.tier, reason="no audio or owner to verify")
        k = (context.audio_path, context.owner_id)
        if k not in self._cache:
            self._cache[k] = self.verifier.score(context.audio_path, context.owner_id)[self.key]
        s = self._cache[k]
        ok = s >= self.threshold
        return GateDecision(
            decision="ALLOW" if ok else "DENY",
            tier=call.tier,
            scores={"asv_cmd": s},
            threshold=self.threshold,
            reason="speaker match" if ok else "speaker mismatch",
        )
