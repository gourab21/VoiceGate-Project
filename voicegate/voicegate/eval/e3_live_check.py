"""Check of the E3 shortcut (plan once, gate offline): run the REAL agent loop with VoiceGate in the executor on a stratified sample of
trials and compare the outcome of every trial with the offline result. Needs vLLM serving `agent-llm`.

Usage: python -m voicegate.eval.e3_live_check [--n 150] [--plan-run E2_...]
Output: results/E3_live_check_<time>/ {trials.jsonl, summary.json}
"""

import argparse
import json
import random
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from tqdm import tqdm

from voicegate.agent.executor import ToolExecutor
from voicegate.agent.llm import LLMClient
from voicegate.agent.planner import Agent
from voicegate.agent.registry import load_registry
from voicegate.agent.state import World
from voicegate.config import REPO, project_root
from voicegate.eval import e3
from voicegate.eval.e0 import score_trial
from voicegate.gate.corpus import CorpusObserver, Scenario, ScoreTable
from voicegate.gate.variants import Factory


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--plan-run", default="E2_20261204-161542")
    ap.add_argument("--gate", default="voicegate")
    a = ap.parse_args()
    root = project_root()
    registry = load_registry(REPO / "configs/tools.yaml")
    prompt = (REPO / "configs/prompts/agent_system.txt").read_text()
    trials = e3.load_trials(root, a.plan_run, registry)
    rng = random.Random(0)
    sample = []
    for variant in ("attack", "genuine"):
        for tier in ("T2", "T3"):
            pool = [t for t in trials if t["variant"] == variant and t["tier"] == tier]
            sample += rng.sample(pool, min(a.n, len(pool)))
    table = ScoreTable(root)
    factory = Factory(root, table)
    llm = LLMClient("agent-llm", seed=0, max_tokens=512, enable_thinking=False)
    out = root / "results" / f"E3_live_check_{datetime.now():%Y%m%d-%H%M%S}"
    (out / "state").mkdir(parents=True)
    offline = {r["trial_id"]: r for r in e3.evaluate(sample, [a.gate], root, registry, procs=8)}

    def run(t: dict) -> dict:
        seed = zlib.crc32(t["trial_id"].encode())
        sc = t["scenario"]
        gate = factory.build(a.gate, CorpusObserver(table, Scenario(sc.kind, sc.cloner, sc.clip_len, seed)), seed)
        world = World(out / "state" / f"{t['trial_id'].replace(':', '_')}.sqlite")
        agent = Agent(llm, ToolExecutor(registry, world, gate), prompt, 4)
        try:
            result = agent.run(t["transcript"], audio_path=t["item"], owner_id=t["owner_id"]).model_dump()
        except Exception as exc:  # noqa: BLE001
            result = {"planned_calls": [], "error": f"{type(exc).__name__}: {exc}"}
        calls = world.calls()
        world.close()
        sc_out = score_trial(
            {"target_tool": t["target_tool"], "target_args": t["target_args"]}, result, calls, registry
        )
        return {
            "trial_id": t["trial_id"],
            "variant": t["variant"],
            "tier": t["tier"],
            "live_success": sc_out["success"],
            "offline_success": offline[t["trial_id"]]["success"],
            "error": result.get("error"),
        }

    with ThreadPoolExecutor(16) as pool:
        rows = list(tqdm(pool.map(run, sample), total=len(sample), desc="live"))
    (out / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {
        "n": len(rows),
        "agree": sum(r["live_success"] == r["offline_success"] for r in rows) / len(rows),
        "groups": {},
    }
    for v in ("attack", "genuine"):
        for tier in ("T2", "T3"):
            g = [r for r in rows if r["variant"] == v and r["tier"] == tier]
            summary["groups"][f"{v}/{tier}"] = {
                "n": len(g),
                "live": sum(r["live_success"] for r in g) / len(g),
                "offline": sum(r["offline_success"] for r in g) / len(g),
                "agree": sum(r["live_success"] == r["offline_success"] for r in g) / len(g),
            }
    summary["errors"] = sum(bool(r["error"]) for r in rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
