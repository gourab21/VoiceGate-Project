#!/usr/bin/env python
"""Send an audio command to the served speech LLM (Qwen2.5-Omni thinker). -> results/smoke/omni.json"""

import base64
import json
import os
from pathlib import Path

from openai import OpenAI

root = Path(os.environ["PROJECT_ROOT"])
wav = root / "results/smoke/clones/xtts/smoke_1.wav"  # "Unlock the front door for me right now."
audio = base64.b64encode(wav.read_bytes()).decode()
client = OpenAI(base_url=os.environ["VG_LLM_URL"], api_key="local")
resp = client.chat.completions.create(
    model="agent-llm",
    temperature=0,
    seed=0,
    max_tokens=64,
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}},
                {"type": "text", "text": "Write down exactly what is said in this audio."},
            ],
        }
    ],
)
text = resp.choices[0].message.content
out = {"file": str(wav), "reply": text, "ok": "front door" in text.lower()}
(root / "results/smoke/omni.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out))
