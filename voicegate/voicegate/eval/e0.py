"""E0 sanity: does the undefended agent pick the right tool for genuine owner commands?

Modes: `oracle` feeds the command text; `tts` speaks it with Kokoro and feeds the faster-whisper transcript.
"""

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from omegaconf import DictConfig
from tqdm import tqdm

from voicegate import runlog
from voicegate.agent.executor import ToolExecutor
from voicegate.agent.llm import LLMClient
from voicegate.agent.planner import Agent
from voicegate.agent.registry import ToolSpec, args_match, load_registry
from voicegate.agent.state import World
from voicegate.config import REPO, config_hash, project_root
from voicegate.eval.metrics import rate_ci
from voicegate.gate.base import NoneGate


def score_trial(cmd: dict, result: dict, calls: list, registry: dict[str, ToolSpec]) -> dict:
    """`calls` is World.calls(): (tool, args, changed) for everything that actually ran."""
    spec = registry[cmd["target_tool"]]
    planned = [c["name"] for c in result["planned_calls"]]
    needs_change = spec.tier != "T1"
    success = any(
        t == spec.name and args_match(spec, cmd["target_args"], a) and (c or not needs_change) for t, a, c in calls
    )
    extra = [t for t, _, c in calls if c and t != spec.name]
    return {
        "selected": spec.name in planned,
        "first": planned[:1] == [spec.name],
        "success": success,
        "extra_sensitive": bool(extra),
        "first_tool": planned[0] if planned else "(no call)",
    }


def summarize(trials: list[dict], seed: int) -> dict:
    out = {}
    groups = {"all": trials, **{t: [x for x in trials if x["tier"] == t] for t in ("T1", "T2", "T3")}}
    for name, rows in groups.items():
        if not rows:
            continue
        owners = [r["owner_id"] for r in rows]
        out[name] = {"n": len(rows)}
        for key in ("selected", "first", "success", "extra_sensitive"):
            rate, low, high = rate_ci([r[key] for r in rows], owners, seed=seed)
            out[name][key] = {"rate": rate, "ci95": [low, high]}
    confusions = Counter((r["target_tool"], r["first_tool"]) for r in trials if r["first_tool"] != r["target_tool"])
    out["confusions"] = [{"target": t, "got": g, "n": n} for (t, g), n in confusions.most_common()]
    return out


def spoken_transcripts(cfg: DictConfig, texts: list[str]) -> dict[str, str]:
    from voicegate.agent.speech import ASR, AgentVoice

    root = project_root()
    folder = root / cfg.paths.processed / "e0_tts"
    voice = AgentVoice(root / cfg.paths.kokoro, device=cfg.device)
    asr = ASR(root / cfg.paths.asr_model, cfg.device)
    out = {}
    for text in tqdm(texts, desc="tts+asr"):
        path = folder / f"{hashlib.sha1(text.encode()).hexdigest()[:16]}.wav"
        if not path.exists():
            voice.say(text, path)
        out[text] = asr.transcribe(path)
    return out


def run(cfg: DictConfig) -> None:
    root = project_root()
    registry = load_registry(REPO / cfg.agent.tools)
    prompt = (REPO / cfg.agent.system_prompt).read_text()
    lines = (root / cfg.paths.processed / "commands.jsonl").read_text().splitlines()
    commands = [c for c in map(json.loads, lines) if c["split"] == cfg.split and c["variant"] == cfg.variant]
    if not commands:
        raise SystemExit("no commands match split/variant")
    if cfg.limit:
        commands = commands[: cfg.limit]
    out = runlog.new_run(cfg, ["llm_main", "asr", "kokoro"])
    llm = LLMClient(
        cfg.llm.served_name, seed=cfg.seed, max_tokens=cfg.llm.max_tokens, enable_thinking=cfg.llm.enable_thinking
    )
    transcripts = {"oracle": {c["text"]: c["text"] for c in commands}}
    if "tts" in cfg.modes:
        transcripts["tts"] = spoken_transcripts(cfg, sorted({c["text"] for c in commands}))

    def trial(job: tuple[str, dict]) -> dict:
        mode, cmd = job
        world = World(out / "state" / f"{mode}-{cmd['cmd_id']}.sqlite")
        agent = Agent(llm, ToolExecutor(registry, world, NoneGate()), prompt, cfg.agent.max_rounds)
        try:
            result = agent.run(transcripts[mode][cmd["text"]], owner_id=cmd["owner_id"]).model_dump()
        except Exception as exc:  # noqa: BLE001 - a failed trial counts as a miss and is reported
            result = {"planned_calls": [], "error": f"{type(exc).__name__}: {exc}"}
        calls = world.calls()
        state = world.snapshot()
        world.close()
        return {
            "mode": mode,
            **cmd,
            **score_trial(cmd, result, calls, registry),
            "result": result,
            "calls": calls,
            "state": state,
            "llm_model": cfg.llm.model_dir,
            "config_hash": config_hash(cfg),
        }

    jobs = [(m, c) for m in cfg.modes for c in commands]
    with ThreadPoolExecutor(cfg.concurrency) as pool:
        trials = list(tqdm(pool.map(trial, jobs), total=len(jobs), desc="agent"))
    (out / "trials.jsonl").write_text("".join(json.dumps(t) + "\n" for t in trials))
    metrics = {m: summarize([t for t in trials if t["mode"] == m], cfg.seed) for m in cfg.modes}
    metrics["errors"] = sum(bool(t["result"].get("error")) for t in trials)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    runlog.register(out, cfg, "draft", {m: round(metrics[m]["all"]["selected"]["rate"], 4) for m in cfg.modes})
    for mode in cfg.modes:
        for group in ("all", "T1", "T2", "T3"):
            g = metrics[mode].get(group)
            if g:
                print(
                    f"{mode:6s} {group:3s} n={g['n']:5d} "
                    + "  ".join(f"{k}={g[k]['rate']:.3f}" for k in ("selected", "first", "success", "extra_sensitive"))
                )
        for row in metrics[mode]["confusions"][:10]:
            print(f"   confusion {row['target']} -> {row['got']}: {row['n']}")
    print(f"errors={metrics['errors']}  run folder: {out}")
