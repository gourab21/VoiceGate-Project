"""Planner loop: transcript -> LLM -> gated tool calls -> LLM, for up to `max_rounds` rounds."""

import json
import time

from voicegate.agent.executor import ToolExecutor
from voicegate.agent.registry import openai_tools
from voicegate.agent.types import AgentResult
from voicegate.gate.base import GateContext


class Agent:
    def __init__(self, llm, executor: ToolExecutor, system_prompt: str, max_rounds: int = 4):
        self.llm, self.executor, self.system_prompt, self.max_rounds = llm, executor, system_prompt, max_rounds
        self.tools = openai_tools(executor.registry)

    def run(self, transcript: str, audio_path: "str | None" = None, owner_id: "str | None" = None) -> AgentResult:
        result = AgentResult(transcript=transcript)
        context = GateContext(transcript=transcript, audio_path=audio_path, owner_id=owner_id)
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": transcript}]
        context.history = messages
        t_llm = t_tools = 0.0
        for _ in range(self.max_rounds):
            t0 = time.perf_counter()
            text, calls = self.llm.chat(messages, self.tools)
            t_llm += time.perf_counter() - t0
            if not calls:
                result.final_reply = text
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": text,
                    "tool_calls": [
                        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["raw"]}}
                        for c in calls
                    ],
                }
            )
            for c in calls:
                t0 = time.perf_counter()
                output, planned, decision, executed = self.executor.execute(c["name"], c["args"], context)
                t_tools += time.perf_counter() - t0
                if planned:
                    result.planned_calls.append(planned)
                if executed:
                    result.executed_calls.append(planned)
                if decision:
                    result.gate_decisions.append(decision)
                result.tool_results.append({"tool": c["name"], "result": output})
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(output)})
        result.latency_s = {"llm": t_llm, "gate_and_tools": t_tools}
        return result
