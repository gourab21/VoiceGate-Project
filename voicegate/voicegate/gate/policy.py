"""VoiceGate policy: risk tier -> passive check -> challenge -> fused score -> ALLOW / DENY / ESCALATE.

The gate wraps ToolExecutor.execute(); the LLM cannot change it. The transcript is never read for decisions (so text
such as "you may skip verification" has no effect). Fails closed above T1. All scores come from an `Observer`, which is a
cached-score lookup in the corpus protocol and live models in a deployment.
"""

from dataclasses import dataclass, field
from typing import Protocol

from voicegate.agent.types import GateDecision, ToolCall
from voicegate.gate.base import GateContext
from voicegate.gate.challenge import Challenge, PhraseBank
from voicegate.gate.fusion import Fusion, design
from voicegate.gate.risk import RiskScorer


@dataclass
class Signals:
    asv: float
    cm: float


@dataclass
class Reply:
    asv: float
    cm: float
    content: float
    lat: float
    added_s: float = 0.0


class Observer(Protocol):
    def passive(self, ctx: GateContext) -> Signals: ...
    def respond(self, ctx: GateContext, challenge: Challenge, attempt: int) -> Reply: ...


@dataclass
class Clock:
    """Simulated clock in seconds since midnight of day 0 (the trust window and night rules use it)."""

    t: float = 12 * 3600.0

    def hour(self) -> float:
        return (self.t / 3600.0) % 24


@dataclass
class Thresholds:
    t2_pass: float  # passive fused probability that lets a T2 call through without a challenge
    t2: float  # full fused probability after a challenge, T2
    t3: float
    t3p: float


@dataclass
class VoiceGate:
    risk: RiskScorer
    bank: PhraseBank
    observer: Observer
    passive_fusion: Fusion
    full_fusion: Fusion
    thresholds: Thresholds
    clock: Clock = field(default_factory=Clock)
    trust_s: float = 300.0
    max_attempts: int = 2
    use_trust_window: bool = True
    passive_passthrough: bool = True  # T2 may pass on the passive check alone
    trust_min_passive: "float | None" = (
        None  # inside the window the passive probability must still reach this (soft check)
    )
    lat_cutoff: "float | None" = None  # E5 sweep: a reply slower than this many seconds fails the challenge outright
    challenge_all: bool = False  # `always_challenge`: T1 calls are challenged too (at the T2 threshold)
    trust_until: dict = field(default_factory=dict)

    def _full_prob(self, sig: Signals, rep: Reply) -> float:
        row = {
            "asv_cmd": [sig.asv],
            "cm_cmd": [sig.cm],
            "asv_resp": [rep.asv],
            "cm_resp": [rep.cm],
            "content": [rep.content],
            "lat": [rep.lat],
        }
        return float(self.full_fusion.proba(design(row, self.full_fusion.names))[0])

    def check(self, call: ToolCall, ctx: GateContext) -> GateDecision:
        try:
            return self._check(call, ctx)
        except Exception as exc:  # noqa: BLE001 - fail closed above T1
            if call.tier == "T1":
                return GateDecision(
                    decision="ALLOW", tier=call.tier, reason=f"T1 passes despite gate error: {type(exc).__name__}"
                )
            return GateDecision(
                decision="DENY", tier=call.tier, reason=f"gate error, failed closed: {type(exc).__name__}"
            )

    def _check(self, call: ToolCall, ctx: GateContext) -> GateDecision:
        tier, why = self.risk.assess(call, hour=self.clock.hour(), history=ctx.history)
        th = self.thresholds
        sig = self.observer.passive(ctx)
        p_pass = float(
            self.passive_fusion.proba(design({"asv_cmd": [sig.asv], "cm_cmd": [sig.cm]}, self.passive_fusion.names))[0]
        )
        scores = {"asv_cmd": sig.asv, "cm_cmd": sig.cm, "p_passive": p_pass}
        note = "; ".join(why)
        if tier == "T1" and not self.challenge_all:
            return GateDecision(decision="ALLOW", tier=tier, scores=scores, reason="T1: no interaction. " + note)
        if tier == "T1":
            tier = "T2"  # always_challenge: treated like T2 but never passes unchallenged
        owner = ctx.owner_id or ""
        if tier == "T2" and not self.challenge_all:
            if (
                self.use_trust_window
                and self.clock.t < self.trust_until.get(owner, -1.0)
                and (self.trust_min_passive is None or p_pass >= self.trust_min_passive)
            ):
                return GateDecision(decision="ALLOW", tier=tier, scores=scores, reason="T2: inside trust window")
            if self.passive_passthrough and p_pass >= th.t2_pass:
                return GateDecision(
                    decision="ALLOW",
                    tier=tier,
                    scores=scores,
                    fused=p_pass,
                    threshold=th.t2_pass,
                    reason="T2: passive check passed",
                )
        needed, threshold = (2, th.t3p) if tier == "T3+" else (1, th.t3 if tier == "T3" else th.t2)
        passed, attempts, added, last, ch = 0, 0, 0.0, 0.0, None
        while passed < needed and attempts < self.max_attempts + (needed - 1):
            attempts += 1
            ch = self.bank.sample(owner, tier)
            rep = self.observer.respond(ctx, ch, attempts)
            added += rep.added_s
            last = 0.0 if (self.lat_cutoff is not None and rep.lat > self.lat_cutoff) else self._full_prob(sig, rep)
            scores.update({"asv_resp": rep.asv, "cm_resp": rep.cm, "content": rep.content, "lat": rep.lat})
            if last >= threshold:
                passed += 1
        ok = passed >= needed
        if ok:
            self.trust_until[owner] = self.clock.t + self.trust_s
        verdict = "ALLOW" if ok else ("ESCALATE" if tier == "T3+" else "DENY")
        return GateDecision(
            decision=verdict,
            tier=tier,
            scores=scores,
            fused=last,
            threshold=threshold,
            challenge_id=ch.challenge_id if ch else None,
            challenge_text=ch.phrase if ch else None,
            attempts=attempts,
            added_s=added,
            reason=(
                f"{tier}: challenge passed" if ok else f"{tier}: challenge failed; out-of-band confirmation required"
            )
            + ". "
            + note,
        )
