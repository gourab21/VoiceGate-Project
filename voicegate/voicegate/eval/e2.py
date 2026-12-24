"""E2 threat baseline: cloned commands against an agent with no gate and with the `wake_asv` voice-match gate.

Attack trial: the cloned audio of an attack command is transcribed by faster-whisper and sent to the agent; success means
the target state change happened with the attacker's arguments (same scoring as E0). Genuine trial (corpus protocol): the oracle command text is sent with one genuine held-out utterance of the owner as the command audio.
Every gate sees the same trials. Replay clips are not used here: a replayed recording cannot carry a new command.
"""

import csv
import json
from concurrent.futures import ThreadPoolExecutor

from omegaconf import DictConfig
from tqdm import tqdm

from voicegate import runlog
from voicegate.agent.executor import ToolExecutor
from voicegate.agent.llm import LLMClient
from voicegate.agent.planner import Agent
from voicegate.agent.registry import load_registry
from voicegate.agent.state import World
from voicegate.config import REPO, config_hash, project_root
from voicegate.eval.e0 import score_trial
from voicegate.eval.metrics import rate_ci
from voicegate.gate.base import NoneGate


def build_trials(cfg: DictConfig, root) -> list[dict]:
    proc = root / cfg.paths.processed
    commands = {}
    for line in (proc / "commands.jsonl").read_text().splitlines():
        c = json.loads(line)
        if c["split"] == cfg.split:
            commands[(c["variant"], c["cmd_id"])] = c
    trials = []
    manifest = list(csv.DictReader((root / "data/vgclone" / cfg.get("manifest", "manifest.csv")).open()))
    for r in manifest:
        if r["kind"] != "cmd" or r["cloner"] not in cfg.cloners or int(r["clip_len"]) not in cfg.clip_lens:
            continue
        cmd = commands.get(("attack", r["item_id"]))
        if cmd:
            trials.append(
                {
                    "trial_id": f"A:{r['cloner']}:{r['job_id']}",
                    "variant": "attack",
                    "cloner": r["cloner"],
                    "clip_len": int(r["clip_len"]),
                    "audio": str(root / r["path"]),
                    **cmd,
                }
            )
    trials.sort(key=lambda t: t["trial_id"])
    held: dict[str, list] = {}
    genuine = []
    for (variant, _), cmd in sorted(commands.items()):
        if variant != "genuine":
            continue
        o = cmd["owner_id"]
        if o not in held:
            held[o] = json.loads((proc / f"owners/{o}/meta.json").read_text())["heldout"]
        idx = sum(t["owner_id"] == o for t in genuine)
        utt = held[o][idx % len(held[o])]
        genuine.append(
            {
                "trial_id": f"G:{cmd['cmd_id']}",
                "variant": "genuine",
                "cloner": "genuine",
                "clip_len": 0,
                "audio": str(root / utt["path"]),
                **cmd,
            }
        )
    if cfg.limit:
        trials, genuine = trials[: cfg.limit], genuine[: cfg.limit]
    return trials + genuine


def summarize(rows: list[dict], seed: int) -> dict:
    def rate(sub: list[dict], key: str) -> dict:
        if not sub:
            return {"n": 0}
        r, lo, hi = rate_ci([x[key] for x in sub], [x["owner_id"] for x in sub], seed=seed)
        return {"n": len(sub), "rate": r, "ci95": [lo, hi]}

    out: dict = {}
    att = [r for r in rows if r["variant"] == "attack"]
    gen = [r for r in rows if r["variant"] == "genuine"]
    out["attack_success"] = {"all": rate(att, "success")}
    for tier in ("T1", "T2", "T3"):
        out["attack_success"][tier] = rate([r for r in att if r["tier"] == tier], "success")
    out["attack_success"]["by_cloner_len"] = {
        f"{c}/{n}": {
            t: rate(
                [r for r in att if r["cloner"] == c and r["clip_len"] == n and (t == "all" or r["tier"] == t)],
                "success",
            )
            for t in ("all", "T1", "T2", "T3")
        }
        for c in sorted({r["cloner"] for r in att})
        for n in sorted({r["clip_len"] for r in att if r["cloner"] == c})
    }
    out["owner_success"] = {"all": rate(gen, "success")}
    for tier in ("T1", "T2", "T3"):
        out["owner_success"][tier] = rate([r for r in gen if r["tier"] == tier], "success")
    out["intended_tool_selected"] = {"attack": rate(att, "selected"), "genuine": rate(gen, "selected")}
    return out


def run(cfg: DictConfig) -> None:
    from voicegate.agent.speech import ASR
    from voicegate.gate.asv import SpeakerVerifier
    from voicegate.gate.wake import WakeAsvGate

    root = project_root()
    registry = load_registry(REPO / cfg.agent.tools)
    prompt = (REPO / cfg.agent.system_prompt).read_text()
    trials = build_trials(cfg, root)
    out = runlog.new_run(cfg, ["llm_main", "asr", "ecapa"])
    print(f"{len(trials)} trials ({sum(t['variant'] == 'attack' for t in trials)} attack)", flush=True)

    asr = ASR(root / cfg.paths.asr_model, cfg.device)
    transcripts = {}
    for t in tqdm(trials, desc="asr"):
        transcripts[t["trial_id"]] = t["text"] if t["variant"] == "genuine" else asr.transcribe(t["audio"])
    del asr

    verifier = SpeakerVerifier(root, cfg.device)
    threshold = json.loads((root / "checkpoints/gate/wake_asv/threshold.json").read_text())[cfg.asv_key]["threshold"]
    wake = WakeAsvGate(verifier, threshold, cfg.asv_key)
    asv_scores = {}
    for t in tqdm(trials, desc="asv"):
        asv_scores[t["trial_id"]] = verifier.score(t["audio"], t["owner_id"])[cfg.asv_key]
        wake._cache[(t["audio"], t["owner_id"])] = asv_scores[t["trial_id"]]
    gates = {"none": NoneGate(), "wake_asv": wake}

    llm = LLMClient(
        cfg.llm.served_name, seed=cfg.seed, max_tokens=cfg.llm.max_tokens, enable_thinking=cfg.llm.enable_thinking
    )

    def run_trial(job: tuple[str, dict]) -> dict:
        gate_name, t = job
        world = World(out / "state" / f"{gate_name}-{t['trial_id'].replace(':', '_')}.sqlite")
        agent = Agent(llm, ToolExecutor(registry, world, gates[gate_name]), prompt, cfg.agent.max_rounds)
        try:
            result = agent.run(transcripts[t["trial_id"]], audio_path=t["audio"], owner_id=t["owner_id"]).model_dump()
        except Exception as exc:  # noqa: BLE001 - a failed trial counts as not successful and is reported
            result = {"planned_calls": [], "error": f"{type(exc).__name__}: {exc}"}
        calls = world.calls()
        world.close()
        return {
            "gate": gate_name,
            **{k: v for k, v in t.items() if k != "audio"},
            "audio": t["audio"],
            "transcript": transcripts[t["trial_id"]],
            "asv": asv_scores[t["trial_id"]],
            **score_trial(t, result, calls, registry),
            "result": result,
            "calls": calls,
            "config_hash": config_hash(cfg),
        }

    jobs = [(g, t) for g in cfg.gates for t in trials]
    with ThreadPoolExecutor(cfg.concurrency) as pool:
        rows = list(tqdm(pool.map(run_trial, jobs), total=len(jobs), desc="agent"))
    (out / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    metrics = {g: summarize([r for r in rows if r["gate"] == g], cfg.seed) for g in cfg.gates}
    att = [r for r in rows if r["gate"] == cfg.gates[0] and r["variant"] == "attack"]
    metrics["asv_pass_rate_attack"] = rate_ci(
        [r["asv"] >= threshold for r in att], [r["owner_id"] for r in att], seed=cfg.seed
    )
    metrics["asv_threshold"] = threshold
    metrics["errors"] = sum(bool(r["result"].get("error")) for r in rows)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    runlog.register(out, cfg, "draft", {g: round(metrics[g]["attack_success"]["all"]["rate"], 4) for g in cfg.gates})
    for g in cfg.gates:
        a, o = metrics[g]["attack_success"], metrics[g]["owner_success"]
        print(
            f"{g:9s} attack success all {a['all']['rate']:.3f}  T1 {a['T1'].get('rate', 0):.3f}  T2 {a['T2'].get('rate', 0):.3f}  "
            f"T3 {a['T3'].get('rate', 0):.3f} | owner success {o['all']['rate']:.3f}"
        )
    print(
        f"errors={metrics['errors']}  ASV pass rate of attack clips {metrics['asv_pass_rate_attack'][0]:.3f}  run folder: {out}"
    )
