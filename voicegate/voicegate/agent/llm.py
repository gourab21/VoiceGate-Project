"""Client for the local OpenAI-compatible server (vLLM)."""

import json
import os

from openai import OpenAI


class LLMClient:
    def __init__(
        self,
        model: str = "agent-llm",
        base_url: "str | None" = None,
        seed: int = 0,
        max_tokens: int = 512,
        enable_thinking: bool = False,
    ):
        self.client = OpenAI(base_url=base_url or os.environ["VG_LLM_URL"], api_key="local", timeout=120)
        self.model, self.seed, self.max_tokens, self.enable_thinking = model, seed, max_tokens, enable_thinking

    def chat(self, messages: list[dict], tools: "list[dict] | None" = None) -> "tuple[str, list[dict]]":
        """Returns (text, tool calls as {id, name, args, raw}). Unparseable arguments become {}."""
        kwargs = {"tools": tools, "tool_choice": "auto"} if tools else {}
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
            seed=self.seed,
            max_tokens=self.max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": self.enable_thinking}},
            **kwargs,
        )
        msg = resp.choices[0].message
        calls = []
        for c in msg.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(
                {
                    "id": c.id,
                    "name": c.function.name,
                    "args": args if isinstance(args, dict) else {},
                    "raw": c.function.arguments,
                }
            )
        return msg.content or "", calls
