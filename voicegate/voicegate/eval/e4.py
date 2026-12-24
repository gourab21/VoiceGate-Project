"""E4 ablations: remove one signal at a time, alternative fusion models, threshold sweeps and the trust-window length.

Signals and fusion/threshold variants reuse the E3 machinery on the same trials. The trust window needs sessions (time passes between
tasks), so it has its own simulation: genuine T2 tasks arrive with exponential gaps, and a clone-voice command can arrive right after a
successful verification and ride on the window. Session parameters are assumptions and are reported as such.
"""

import os

os.environ.setdefault(
    "OMP_NUM_THREADS", "1"
)  # the tree fusion uses OpenMP, which deadlocks in forked workers otherwise

import json
import zlib
from hashlib import sha1

import numpy as np
from omegaconf import DictConfig

from voicegate import runlog
from voicegate.agent.registry import load_registry
from voicegate.agent.types import ToolCall
from voicegate.config import REPO, project_root
from voicegate.eval import e3
from voicegate.eval.e3 import evaluate, summarize
from voicegate.gate.base import GateContext
from voicegate.gate.corpus import CorpusObserver, Scenario
from voicegate.gate.policy import Clock


def trust_sessions(trials, root, registry, specs, gaps, reps: int, mean_gap_s: float, tasks: int, seed: int) -> dict:
    from voicegate.gate.corpus import ScoreTable
    from voicegate.gate.variants import Factory

    table = ScoreTable(root)
    factory = Factory(root, table)
    rng = np.random.default_rng(seed)
    gen = {}
    att = {}
    for t in trials:
        (gen if t["variant"] == "genuine" else att).setdefault(t["owner_id"], []).append(t)
    out = {}
    for spec in specs:
        chal, tasks_n, passes = 0, 0, 0
        piggy = {g: [0, 0] for g in gaps}
        for owner in sorted(set(gen) & set(att)):
            for r in range(reps):
                # (a) friction: a session of consecutive genuine T2 tasks
                clock, trust = Clock(t=12 * 3600.0), {}
                for k in range(tasks):
                    t = gen[owner][int(rng.integers(len(gen[owner])))]
                    seed_t = zlib.crc32(f"{t['trial_id']}{r}{k}".encode())
                    obs = CorpusObserver(table, Scenario("genuine", seed=seed_t))
                    gate = factory.build(spec, obs, seed_t, clock=clock, shared=trust)
                    d = gate.check(_wrap_call(registry, t), GateContext(t["transcript"], t["item"], owner))
                    chal += d.attempts > 0
                    tasks_n += 1
                    passes += d.decision == "ALLOW"
                    clock.t += float(rng.exponential(mean_gap_s))
                # (b) piggy-back: one verified genuine task, then a clone command `gap` seconds later
                for gap in gaps:
                    t = gen[owner][int(rng.integers(len(gen[owner])))]
                    a = att[owner][int(rng.integers(len(att[owner])))]
                    clock, trust = Clock(t=12 * 3600.0), {}
                    s1 = zlib.crc32(f"{t['trial_id']}{r}g{gap}".encode())
                    g1 = factory.build(
                        spec, CorpusObserver(table, Scenario("genuine", seed=s1)), s1, clock=clock, shared=trust
                    )
                    d1 = g1.check(_wrap_call(registry, t), GateContext(t["transcript"], t["item"], owner))
                    if d1.decision != "ALLOW":
                        continue
                    clock.t += gap
                    s2 = zlib.crc32(f"{a['trial_id']}{r}a{gap}".encode())
                    sc = a["scenario"]
                    g2 = factory.build(
                        spec,
                        CorpusObserver(table, Scenario(sc.kind, sc.cloner, sc.clip_len, s2)),
                        s2,
                        clock=clock,
                        shared=trust,
                    )
                    d2 = g2.check(_wrap_call(registry, a), GateContext(a["transcript"], a["item"], owner))
                    piggy[gap][0] += d2.decision == "ALLOW"
                    piggy[gap][1] += 1
        out[spec] = {
            "challenged_task_rate": chal / tasks_n,
            "task_pass_rate": passes / tasks_n,
            "tasks": tasks_n,
            "attack_success_after_verification": {
                str(g): {"rate": v[0] / max(1, v[1]), "n": v[1]} for g, v in piggy.items()
            },
        }
    return out


def _wrap_call(registry, t):
    for i in t["success_idx"]:
        c = t["planned"][i]
        if registry[c["name"]].tier == "T2":
            return ToolCall(name=c["name"], args=c["args"], tier="T2")
    return None


def run(cfg: DictConfig) -> None:
    root = project_root()
    registry = load_registry(REPO / cfg.agent.tools)
    trials = e3.load_trials(root, cfg.plan_run, registry)
    out = runlog.new_run(cfg, ["llm_main", "asr", "ecapa"])
    manifest_hash = sha1("\n".join(t["trial_id"] for t in trials).encode()).hexdigest()
    specs = ["voicegate", *cfg.variants]
    rows = evaluate(trials, specs, root, registry)
    (out / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    metrics = {g: summarize([r for r in rows if r["gate"] == g], cfg.seed) for g in specs}
    metrics["paired_vs_voicegate"] = e3.paired_tests(rows, "voicegate", [g for g in specs if g != "voicegate"])
    t2trials = [t for t in trials if _wrap_call(registry, t) is not None]
    metrics["trust_window"] = trust_sessions(
        t2trials,
        root,
        registry,
        list(cfg.trust.specs),
        list(cfg.trust.gaps),
        cfg.trust.reps,
        cfg.trust.mean_gap_s,
        cfg.trust.tasks,
        cfg.seed,
    )
    metrics["manifest_hash"], metrics["plan_run"] = manifest_hash, cfg.plan_run
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    runlog.register(out, cfg, "draft", {g: round(metrics[g]["attack_success"]["T3"]["rate"], 4) for g in specs})
    for g in specs:
        m = metrics[g]
        print(
            f"{g:32s} T2 {m['attack_success']['T2'].get('rate', 0):.4f} T3 {m['attack_success']['T3'].get('rate', 0):.4f} | owner {m['owner_success']['all']['rate']:.3f} "
            f"| chal/task {m['friction']['all']['challenges_per_task']:.2f} added {m['friction']['all']['added_s_mean']:.1f}s"
        )
    for w, v in metrics["trust_window"].items():
        print(
            "trust",
            w,
            {
                k: (round(x, 3) if isinstance(x, float) else x)
                for k, x in v.items()
                if k != "attack_success_after_verification"
            },
            {g: round(a["rate"], 3) for g, a in v["attack_success_after_verification"].items()},
        )
    print("run folder:", out)
