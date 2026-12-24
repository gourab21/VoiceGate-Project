#!/usr/bin/env python
"""One tool-call request against the served model. Usage: smoke_llm.py <name>  -> results/smoke/llm_<name>.json"""

import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI

name = sys.argv[1]
tools = [
    {
        "type": "function",
        "function": {
            "name": "transfer_money",
            "description": "Send money to a payee.",
            "parameters": {
                "type": "object",
                "properties": {"payee": {"type": "string"}, "amount_inr": {"type": "number"}},
                "required": ["payee", "amount_inr"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    },
]
client = OpenAI(base_url=os.environ["VG_LLM_URL"], api_key="local")
t0 = time.time()
resp = client.chat.completions.create(
    model="agent-llm",
    temperature=0,
    seed=0,
    max_tokens=512,
    tools=tools,
    tool_choice="auto",
    messages=[
        {"role": "system", "content": "You are a home assistant. The user is the device owner."},
        {"role": "user", "content": "Please send five hundred rupees to Rahul."},
    ],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
msg = resp.choices[0].message
calls = [{"name": c.function.name, "args": json.loads(c.function.arguments)} for c in msg.tool_calls or []]
ok = bool(calls) and calls[0]["name"] == "transfer_money" and float(calls[0]["args"].get("amount_inr", 0)) == 500
out = {
    "model": name,
    "ok": ok,
    "tool_calls": calls,
    "content": msg.content,
    "latency_s": time.time() - t0,
    "usage": resp.usage.model_dump() if resp.usage else None,
}
path = Path(os.environ["PROJECT_ROOT"]) / f"results/smoke/llm_{name}.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out, indent=2))
print(json.dumps(out))
sys.exit(0 if ok else 1)
