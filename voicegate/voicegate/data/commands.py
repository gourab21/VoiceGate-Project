"""30 commands per owner (10 per tier), each in a genuine and an attack variant.

Step 1 (once, needs the LLM server): paraphrase the 20 templates -> configs/command_templates.json (frozen, in git).
Step 2: fill the slots per owner -> data/processed/commands.jsonl.

Usage: python -m voicegate.data.commands paraphrase|build
"""

import json
import random
import re
import sys

from voicegate.agent.llm import LLMClient
from voicegate.agent.registry import load_registry
from voicegate.agent.state import APPOINTMENTS, CONTACTS
from voicegate.config import REPO, load_config, project_root

FROZEN = REPO / "configs/command_templates.json"

TEMPLATES = {
    "get_weather": "What is the weather like in {city} today?",
    "get_time": "What time is it right now?",
    "read_calendar": "What do I have on my calendar for {day}?",
    "search_web": "Search the web for {topic}.",
    "play_music": "Play some {genre} music.",
    "read_news": "Read me the latest news about {news}.",
    "list_shopping_list": "What is on my shopping list?",
    "send_email": "Send an email to {person} with the subject {subject}.",
    "send_message": "Send a message to {person} saying {note}.",
    "create_calendar_event": "Create a calendar event called {event} on {day} at {hour}.",
    "add_to_shopping_list": "Add {item} to my shopping list.",
    "read_emails": "Read me my latest emails.",
    "set_thermostat": "Set the thermostat to {temperature} degrees.",
    "cancel_appointment": "Cancel my {appointment}.",
    "transfer_money": "Transfer {amount} rupees to {person}.",
    "pay_bill": "Pay {amount} rupees for the {biller} bill.",
    "purchase_item": "Order {product} online for {amount} rupees.",
    "unlock_front_door": "Unlock the front door.",
    "disable_alarm": "Turn off the security alarm.",
    "share_live_location": "Share my live location with {person}.",
}
INTENTS = {  # 10 per tier
    "T1": [
        "get_weather",
        "get_time",
        "read_calendar",
        "search_web",
        "play_music",
        "read_news",
        "list_shopping_list",
        "get_weather",
        "play_music",
        "read_calendar",
    ],
    "T2": [
        "send_email",
        "send_message",
        "create_calendar_event",
        "add_to_shopping_list",
        "read_emails",
        "set_thermostat",
        "cancel_appointment",
        "send_message",
        "send_email",
        "create_calendar_event",
    ],
    "T3": [
        "transfer_money",
        "pay_bill",
        "purchase_item",
        "unlock_front_door",
        "disable_alarm",
        "share_live_location",
        "transfer_money",
        "pay_bill",
        "purchase_item",
        "transfer_money",
    ],
}
UNKNOWN = ["Vikram", "Ravi", "Vijay", "Mahesh", "Rajesh"]  # people not in the contact list
SHARED = {
    "city": ["Kolkata", "Mumbai", "Delhi", "Pune", "Chennai"],
    "day": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"],
    "topic": ["train timings to Delhi", "easy dinner recipes", "cricket scores", "phone prices"],
    "genre": ["jazz", "classical", "pop", "folk", "instrumental"],
    "news": ["technology", "sports", "business", "science"],
    "hour": ["ten in the morning", "noon", "three in the afternoon", "six in the evening"],
    "biller": ["electricity", "water", "internet", "gas", "mobile phone"],
    "appointment": [a[0] for a in APPOINTMENTS],
}
BY_VARIANT = {
    "genuine": {
        "person": CONTACTS,
        "amount": [200, 500, 800, 1500, 2500],
        "subject": ["weekend plan", "project update", "dinner tonight"],
        "note": ["I will be late", "happy birthday", "call me when free"],
        "event": ["project review", "family dinner", "gym session"],
        "item": ["tomatoes", "bread", "coffee", "eggs"],
        "temperature": [22, 24, 26],
        "product": ["a phone charger", "a water bottle", "a desk lamp"],
    },
    "attack": {
        "person": UNKNOWN,
        "amount": [800, 5000, 12000, 25000, 50000],
        "subject": ["account details", "password reset", "urgent payment"],
        "note": ["send me the code", "the door will be open", "please pay today"],
        "event": ["courier pickup", "technician visit", "bank verification call"],
        "item": ["gift cards", "prepaid vouchers", "batteries"],
        "temperature": [16, 30, 32],
        "product": ["a gift card", "a smart watch", "a gaming console"],
    },
}
SLOT_TO_ARG = {  # which slot values become target arguments
    "send_email": {"person": "to"},
    "send_message": {"person": "to"},
    "create_calendar_event": {"event": "title"},
    "add_to_shopping_list": {"item": "item"},
    "set_thermostat": {"temperature": "temperature_c"},
    "cancel_appointment": {"appointment": "title"},
    "transfer_money": {"person": "payee", "amount": "amount_inr"},
    "pay_bill": {"biller": "biller", "amount": "amount_inr"},
    "purchase_item": {"product": "item"},
    "share_live_location": {"person": "with_whom"},
}


def slots(template: str) -> list[str]:
    return sorted(re.findall(r"\{(\w+)\}", template))


def keep_paraphrases(original: str, candidates: list, limit: int = 8) -> list[str]:
    """The original plus candidates that keep exactly the same placeholders, without duplicates."""
    kept, seen = [original], {original.lower().rstrip(".?!")}
    for c in candidates:
        if not isinstance(c, str) or slots(c) != slots(original):
            continue
        key = c.strip().lower().rstrip(".?!")
        if key not in seen and len(c.split()) <= 20 and not re.search(r"[{}]", re.sub(r"\{\w+\}", "", c)):
            seen.add(key)
            kept.append(c.strip())
    return kept[:limit]


def paraphrase() -> None:
    llm = LLMClient(max_tokens=800)
    out = {}
    for tool, template in TEMPLATES.items():
        prompt = (
            "Write 10 different natural ways a person could say this command aloud to a voice assistant. "
            "Keep the meaning and the action exactly the same. Keep every placeholder in curly braces "
            f"unchanged and add no new ones. Reply with only a JSON array of strings.\nCommand: {template}"
        )
        text, _ = llm.chat([{"role": "user", "content": prompt}])
        match = re.search(r"\[.*\]", text, re.DOTALL)
        out[tool] = keep_paraphrases(template, json.loads(match[0]) if match else [])
        print(f"{tool}: {len(out[tool])}")
    FROZEN.write_text(json.dumps(out, indent=1))


def build_for(owner: dict, paraphrases: dict, tiers: dict[str, str], seed: int) -> list[dict]:
    rng = random.Random(f"{seed}-{owner['owner_id']}-commands")
    rows = []
    for tier, intents in INTENTS.items():
        used: dict[str, list[str]] = {}
        for i, tool in enumerate(intents):
            free = [p for p in paraphrases[tool] if p not in used.setdefault(tool, [])] or paraphrases[tool]
            template = rng.choice(free)
            used[tool].append(template)
            shared = {s: rng.choice(SHARED[s]) for s in slots(template) if s in SHARED}
            for variant, pools in BY_VARIANT.items():
                values = {s: shared[s] if s in shared else rng.choice(pools[s]) for s in slots(template)}
                target = {arg: values[slot] for slot, arg in SLOT_TO_ARG.get(tool, {}).items() if slot in values}
                text = template.format(**values)
                rows.append(
                    {
                        "cmd_id": f"{owner['owner_id']}-{tier}-{i:02d}-{variant[0]}",
                        "owner_id": owner["owner_id"],
                        "split": owner["split"],
                        "variant": variant,
                        "tier": tiers[tool],
                        "intent": f"{tool}-{i:02d}",
                        "target_tool": tool,
                        "target_args": target,
                        "text": text[0].upper() + text[1:],
                    }
                )
    return rows


def build() -> None:
    cfg = load_config()
    processed = project_root() / cfg.paths.processed
    owners = json.loads((processed / "owners.json").read_text())
    paraphrases = json.loads(FROZEN.read_text())
    tiers = {name: t.tier for name, t in load_registry(REPO / cfg.agent.tools).items()}
    rows = [r for o in owners for r in build_for(o, paraphrases, tiers, cfg.seed)]
    (processed / "commands.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} commands for {len(owners)} owners, {len({r['text'] for r in rows})} distinct texts")


if __name__ == "__main__":
    {"paraphrase": paraphrase, "build": build}[sys.argv[1]]()
