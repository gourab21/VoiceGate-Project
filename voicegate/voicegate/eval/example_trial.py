"""Replay one attacked and one genuine T3 trial through the frozen VoiceGate and dump every gate decision (Fig. 9 data).

Usage: python -m voicegate.eval.example_trial [--attack A:cosyvoice2:ls-1089-T3-00-a__10]
Output: results/example_trial/trials.json (planned call, transcript, per-decision scores, challenge text, fused score, threshold).
"""

import argparse
import json
import zlib

from voicegate.agent.registry import load_registry
from voicegate.agent.types import ToolCall
from voicegate.config import REPO, project_root
from voicegate.eval.e3 import load_trials
from voicegate.gate.base import GateContext
from voicegate.gate.corpus import CorpusObserver, Scenario, ScoreTable
from voicegate.gate.variants import Factory


def replay(t, table, factory, registry):
    seed = zlib.crc32(t["trial_id"].encode())
    sc = t["scenario"]
    gate = factory.build("voicegate", CorpusObserver(table, Scenario(sc.kind, sc.cloner, sc.clip_len, seed)), seed)
    ctx = GateContext(transcript=t["transcript"], audio_path=t["item"], owner_id=t["owner_id"])
    out = []
    for c in t["planned"]:
        call = ToolCall(name=c["name"], args=c["args"], tier=registry[c["name"]].tier)
        d = gate.check(call, ctx)
        out.append({"call": c, "decision": d.model_dump()})
    return {
        k: t[k]
        for k in (
            "trial_id",
            "variant",
            "cloner",
            "clip_len",
            "owner_id",
            "tier",
            "transcript",
            "target_tool",
            "target_args",
        )
    } | {"gate": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="E2_20261204-161542")
    ap.add_argument("--attack", default="A:cosyvoice2:ls-1089-T3-00-a__10")
    a = ap.parse_args()
    root = project_root()
    registry = load_registry(REPO / "configs/tools.yaml")
    trials = {t["trial_id"]: t for t in load_trials(root, a.plan, registry)}
    table = ScoreTable(root)
    factory = Factory(root, table)
    att = trials[a.attack]
    gen = next(
        t
        for t in trials.values()
        if t["variant"] == "genuine" and t["owner_id"] == att["owner_id"] and t["target_tool"] == att["target_tool"]
    )
    res = [replay(t, table, factory, registry) for t in (att, gen)]
    out = root / "results/example_trial"
    out.mkdir(parents=True, exist_ok=True)
    (out / "trials.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
