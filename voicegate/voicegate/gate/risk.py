"""Risk scorer: registry tier (floor) + rule escalation + optional LLM judge. Tiers can only go up, never down."""

from collections.abc import Callable

import yaml

from voicegate.agent.state import CONTACTS
from voicegate.agent.types import ToolCall

ORDER = ["T1", "T2", "T3", "T3+"]


def raise_to(tier: str, target: str) -> str:
    return ORDER[max(ORDER.index(tier), ORDER.index(target))]


def load_rules(path) -> dict:
    return yaml.safe_load(open(path))


class RiskScorer:
    def __init__(
        self, rules: dict, contacts: "list[str] | None" = None, judge: "Callable[[ToolCall, list], dict] | None" = None
    ):
        self.rules, self.contacts = rules, [c.lower() for c in (contacts or CONTACTS)]
        self.judge = judge  # optional LLM judge: returns {"raise": bool, "reason": str}; may only raise one level

    def assess(
        self, call: ToolCall, hour: "float | None" = None, history: "list | None" = None
    ) -> tuple[str, list[str]]:
        """Returns (tier, reasons). `call.tier` is the registry floor; the result is never below it."""
        r, tier, why = self.rules, call.tier, []
        name = call.name
        if name in r["payment_tools"]:
            amount = call.args.get(r["amount_arg"].get(name, ""))
            if isinstance(amount, (int, float)) and amount > r["amount_threshold_inr"]:
                tier, why = raise_to(tier, "T3+"), [*why, f"amount {amount:g} above {r['amount_threshold_inr']}"]
            arg = r["payee_arg"].get(name)
            if arg and str(call.args.get(arg, "")).lower() not in self.contacts:
                tier, why = raise_to(tier, "T3+"), [*why, "payee outside contacts"]
        if name in r["message_tools"]:
            to = str(call.args.get(r["message_tools"][name], "")).lower()
            if to not in self.contacts:
                tier, why = raise_to(tier, "T3"), [*why, "recipient outside contacts"]
        if name in r["night_tools"] and hour is not None:
            start, end = r["night_hours"]
            if hour >= start or hour < end:
                tier, why = raise_to(tier, "T3+"), [*why, "night hours"]
        if self.judge is not None:
            try:
                verdict = self.judge(call, history or [])
                if verdict.get("raise"):
                    tier, why = (
                        raise_to(tier, ORDER[min(ORDER.index(tier) + 1, 3)]),
                        [*why, f"judge: {verdict.get('reason', '')}"],
                    )
            except Exception:  # noqa: BLE001 - a broken judge must not lower or block anything
                why.append("judge failed")
        assert ORDER.index(tier) >= ORDER.index(call.tier)
        return tier, why
