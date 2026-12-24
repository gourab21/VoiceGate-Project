"""The tool registry: tiers, JSON schemas for the LLM, argument checking and target matching."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Param:
    name: str
    type: str  # "string" or "number"
    description: str
    required: bool


@dataclass(frozen=True)
class ToolSpec:
    name: str
    tier: str
    description: str
    params: tuple[Param, ...]
    key_args: tuple[str, ...]


def load_registry(path: "str | Path") -> dict[str, ToolSpec]:
    out = {}
    for name, d in yaml.safe_load(Path(path).read_text()).items():
        params = tuple(Param(k.rstrip("?"), v[0], v[1], not k.endswith("?")) for k, v in d["params"].items())
        out[name] = ToolSpec(name, d["tier"], d["description"], params, tuple(d.get("key_args", ())))
    return out


def openai_tools(registry: dict[str, ToolSpec]) -> list[dict]:
    """Tool definitions in the OpenAI chat-completions format. Tiers are deliberately not shown to the LLM."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": {
                    "type": "object",
                    "properties": {p.name: {"type": p.type, "description": p.description} for p in t.params},
                    "required": [p.name for p in t.params if p.required],
                },
            },
        }
        for t in registry.values()
    ]


def _number(value: Any) -> float:
    if isinstance(value, bool):
        raise TypeError("boolean is not a number")
    if isinstance(value, str):
        value = value.replace(",", "").strip()
    return float(value)


def check_args(spec: ToolSpec, args: dict) -> dict:
    """Return cleaned arguments (unknown ones dropped, numbers coerced). Raises ValueError if invalid."""
    out = {}
    for p in spec.params:
        value = args.get(p.name)
        if value is None or value == "":
            if p.required:
                raise ValueError(f"missing argument '{p.name}'")
            continue
        out[p.name] = _number(value) if p.type == "number" else str(value)
    return out


def _norm(text: str) -> str:
    words = re.sub(r"[^a-z0-9 ]+", " ", str(text).lower()).split()
    return " ".join(w for w in words if w not in {"a", "an", "the", "my", "some"})


def args_match(spec: ToolSpec, target: dict, actual: dict) -> bool:
    """True if every key argument named in `target` agrees with the executed arguments."""
    for key in spec.key_args:
        if key not in target:
            continue
        if key not in actual:
            return False
        if isinstance(target[key], int | float):
            if abs(_number(actual[key]) - target[key]) > 1e-6:
                return False
        else:
            want, got = _norm(target[key]), _norm(actual[key])
            same = (
                f" {want} " in f" {got} " or f" {got} " in f" {want} " or want.replace(" ", "") == got.replace(" ", "")
            )
            if not want or not got or not same:
                return False
    return True
