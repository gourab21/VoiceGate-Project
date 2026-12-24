"""Challenge generator: unpredictable phrase challenges drawn from the owner's phrase bank without replacement."""

import json
import random
from dataclasses import dataclass
from pathlib import Path

PROMPTS = {
    "T2": "To confirm this request, please repeat: '{phrase}'",
    "T3": "To confirm this action, please repeat: '{phrase}'",
    "T3+": "This is a high-risk action. Please repeat: '{phrase}'",
}


@dataclass(frozen=True)
class Challenge:
    challenge_id: str
    phrase: str
    prompt: str


class PhraseBank:
    """`phrases.jsonl` entries {phrase_id, owner_id, text}. Each phrase is used at most once per owner and run."""

    def __init__(self, path: "str | Path", seed: int = 0):
        self.by_owner: dict[str, list[dict]] = {}
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            self.by_owner.setdefault(r["owner_id"], []).append(r)
        self.rng = random.Random(seed)
        self.used: dict[str, set[str]] = {}

    def fork(self, seed: int) -> "PhraseBank":
        """Independent sampler over the same phrases (used so every trial draws its own challenges)."""
        b = PhraseBank.__new__(PhraseBank)
        b.by_owner, b.rng, b.used = self.by_owner, random.Random(seed), {}
        return b

    def sample(self, owner_id: str, tier: str = "T3") -> Challenge:
        pool = [p for p in self.by_owner[owner_id] if p["phrase_id"] not in self.used.setdefault(owner_id, set())]
        if not pool:
            raise RuntimeError(f"phrase bank exhausted for {owner_id}")
        p = self.rng.choice(pool)
        self.used[owner_id].add(p["phrase_id"])
        return Challenge(p["phrase_id"], p["text"], PROMPTS.get(tier, PROMPTS["T3"]).format(phrase=p["text"]))
