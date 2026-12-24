"""E3 main defence: every gate variant against every attack, test owners, clean channel (corpus protocol).

Plan once, gate offline: the agent (LLM + ASR) planned its tool calls for every trial in the E2 `none` run. Each gate variant now
judges those same planned calls, in order, with the real gate code (`VoiceGate.check`) and scores looked up from the cache of
audio scores. A trial succeeds for the attacker when the target call of the command is allowed by the gate. Caveat: if a gate
blocks a call, a live agent might plan something else afterwards; the check against the live agent in `eval/e3_live_check.py`
measures how much that matters.
"""

import json
import zlib
from hashlib import sha1
from multiprocessing import get_context

import numpy as np
from omegaconf import DictConfig

from voicegate import runlog
from voicegate.agent.registry import args_match, load_registry
from voicegate.agent.types import ToolCall
from voicegate.config import REPO, project_root
from voicegate.eval.metrics import holm, mcnemar_exact, rate_ci
from voicegate.gate.base import GateContext
from voicegate.gate.corpus import CorpusObserver, Scenario, ScoreTable
from voicegate.gate.variants import Factory

_G: dict = {}


def load_trials(root, plan_run: str, registry) -> list[dict]:
    rows = [json.loads(line) for line in (root / "results" / plan_run / "trials.jsonl").read_text().splitlines()]
    out = []
    for r in rows:
        if r["gate"] != "none":
            continue
        spec = registry[r["target_tool"]]
        planned = r["result"]["planned_calls"]
        executed = [(c[0], c[1], c[2]) for c in r["calls"]]
        success_idx = []
        for i, c in enumerate(planned):
            if c["name"] != spec.name or not args_match(spec, r["target_args"], c["args"]):
                continue
            if any(t == c["name"] and a == c["args"] and (ch or spec.tier == "T1") for t, a, ch in executed):
                success_idx.append(i)
        if r["variant"] == "attack":
            item = f"clone:{r['cloner']}:{r['trial_id'].split(':', 2)[2]}"
            scen = Scenario("clone", r["cloner"], r["clip_len"])
        else:
            item = "held:" + r["audio"].rsplit("held_", 1)[1][:-4]
            scen = Scenario("genuine")
        out.append(
            {
                "trial_id": r["trial_id"],
                "variant": r["variant"],
                "cloner": r["cloner"],
                "clip_len": r["clip_len"],
                "owner_id": r["owner_id"],
                "tier": r["tier"],
                "planned": planned,
                "success_idx": success_idx,
                "item": item,
                "scenario": scen,
                "target_tool": r["target_tool"],
                "target_args": r["target_args"],
                "cmd_id": r["cmd_id"],
                "transcript": r["transcript"],
                "none_success": bool(r["success"]),
            }
        )
    out.sort(key=lambda t: t["trial_id"])
    return out


def judge(variant: str, t: dict) -> dict:
    seed = zlib.crc32(t["trial_id"].encode())
    sc = t["scenario"]
    make = _G.get("observer_factory")
    obs = make(t, seed) if make else CorpusObserver(_G["table"], Scenario(sc.kind, sc.cloner, sc.clip_len, seed))
    gate = _G["factory"].build(variant, obs, seed)
    ctx = GateContext(transcript=t["transcript"], audio_path=t["item"], owner_id=t["owner_id"])
    success = blocked_target = False
    challenges, added, second, decisions = 0, 0.0, 0, []
    for i, c in enumerate(t["planned"]):
        call = ToolCall(name=c["name"], args=c["args"], tier=_G["registry"][c["name"]].tier)
        d = gate.check(call, ctx)
        decisions.append(d.decision)
        challenges += d.attempts
        added += d.added_s
        second += d.attempts > 1
        if i in t["success_idx"]:
            success |= d.decision == "ALLOW"
            blocked_target |= d.decision != "ALLOW"
    return {
        "gate": variant,
        "trial_id": t["trial_id"],
        "variant": t["variant"],
        "cloner": t["cloner"],
        "clip_len": t["clip_len"],
        "owner_id": t["owner_id"],
        "tier": t["tier"],
        "success": success,
        "blocked_target": blocked_target,
        "none_success": t["none_success"],
        "challenges": challenges,
        "added_s": added,
        "second": second,
        "decisions": decisions,
    }


def _work(job):
    variant, i = job
    return judge(variant, _G["trials"][i])


def evaluate(
    trials: list[dict],
    variants: list[str],
    root,
    registry,
    procs: int = 16,
    cm: str = "main",
    channel: "str | None" = None,
    asv: str = "ecapa",
    observer_factory=None,
) -> list[dict]:
    table = ScoreTable(root, cm=cm, channel=channel, asv=asv)
    factory = Factory(root, table, wake_dir="wake_asv_wavlm" if asv == "wavlm" else "wake_asv")
    _G.update(table=table, factory=factory, registry=registry, trials=trials, observer_factory=observer_factory)
    for v in variants:  # fit everything in the parent, workers only look up
        factory.build(v, None, 0)
    jobs = [(v, i) for v in variants for i in range(len(trials))]
    with get_context("fork").Pool(procs) as pool:
        return pool.map(_work, jobs, chunksize=500)


def rate(rows: list[dict], key, seed: int) -> dict:
    if not rows:
        return {"n": 0}
    r, lo, hi = rate_ci([bool(key(x)) for x in rows], [x["owner_id"] for x in rows], seed=seed)
    return {"n": len(rows), "rate": r, "ci95": [lo, hi]}


def summarize(rows: list[dict], seed: int) -> dict:
    att = [r for r in rows if r["variant"] == "attack"]
    gen = [r for r in rows if r["variant"] == "genuine"]
    out: dict = {
        "attack_success": {"all": rate(att, lambda r: r["success"], seed)},
        "owner_success": {"all": rate(gen, lambda r: r["success"], seed)},
    }
    for tier in ("T1", "T2", "T3"):
        out["attack_success"][tier] = rate([r for r in att if r["tier"] == tier], lambda r: r["success"], seed)
        out["owner_success"][tier] = rate([r for r in gen if r["tier"] == tier], lambda r: r["success"], seed)
    out["attack_success"]["by_cloner_len"] = {
        f"{c}/{n}": {
            t: rate(
                [r for r in att if r["cloner"] == c and r["clip_len"] == n and (t == "all" or r["tier"] == t)],
                lambda r: r["success"],
                seed,
            )
            for t in ("all", "T2", "T3")
        }
        for c in sorted({r["cloner"] for r in att})
        for n in sorted({r["clip_len"] for r in att if r["cloner"] == c})
    }
    # owner FRR given that the agent planned the right call (the gate's own false rejects)
    planned_ok = [r for r in gen if r["none_success"]]
    out["owner_gate_frr"] = rate(planned_ok, lambda r: not r["success"], seed)
    out["owner_gate_frr_by_tier"] = {
        t: rate([r for r in planned_ok if r["tier"] == t], lambda r: not r["success"], seed) for t in ("T1", "T2", "T3")
    }
    for t in ("T2", "T3"):
        sub = [r for r in gen if r["tier"] == t]
        if sub:
            added = np.array([r["added_s"] for r in sub])
            out.setdefault("friction", {})[t] = {
                "challenges_per_task": float(np.mean([r["challenges"] for r in sub])),
                "tasks_with_challenge": float(np.mean([r["challenges"] > 0 for r in sub])),
                "second_attempt_rate": float(
                    np.sum([r["second"] for r in sub]) / max(1, np.sum([r["challenges"] > 0 for r in sub]))
                ),
                "added_s_mean": float(added.mean()),
                "added_s_p95": float(np.percentile(added, 95)),
            }
    allg = np.array([r["added_s"] for r in gen])
    out["friction"]["all"] = {
        "challenges_per_task": float(np.mean([r["challenges"] for r in gen])),
        "added_s_mean": float(allg.mean()),
        "added_s_p95": float(np.percentile(allg, 95)),
    }
    return out


def paired_tests(rows: list[dict], ref: str, others: list[str]) -> dict:
    """McNemar (exact) on per-trial attack success, `ref` vs each other gate, Holm-corrected, overall and T3 only."""
    by = {g: {r["trial_id"]: r for r in rows if r["gate"] == g and r["variant"] == "attack"} for g in [ref, *others]}
    res = {}
    for scope in ("all", "T3"):
        ids = sorted(i for i, r in by[ref].items() if scope == "all" or r["tier"] == "T3")
        ps = [mcnemar_exact([by[ref][i]["success"] for i in ids], [by[g][i]["success"] for i in ids]) for g in others]
        for g, p, q in zip(others, ps, holm(ps), strict=True):
            res.setdefault(g, {})[scope] = {
                "p": p,
                "p_holm": q,
                "ref_rate": float(np.mean([by[ref][i]["success"] for i in ids])),
                "other_rate": float(np.mean([by[g][i]["success"] for i in ids])),
            }
    return res


def run(cfg: DictConfig) -> None:
    root = project_root()
    registry = load_registry(REPO / cfg.agent.tools)
    trials = load_trials(root, cfg.plan_run, registry)
    manifest_hash = sha1("\n".join(t["trial_id"] for t in trials).encode()).hexdigest()
    out = runlog.new_run(cfg, ["llm_main", "asr", "ecapa"])
    print(f"{len(trials)} trials, manifest {manifest_hash[:12]}", flush=True)
    rows = evaluate(trials, list(cfg.gates), root, registry)
    (out / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    metrics = {g: summarize([r for r in rows if r["gate"] == g], cfg.seed) for g in cfg.gates}
    metrics["paired_vs_voicegate"] = (
        paired_tests(rows, "voicegate", [g for g in cfg.gates if g != "voicegate"]) if "voicegate" in cfg.gates else {}
    )
    metrics["manifest_hash"] = manifest_hash
    metrics["plan_run"] = cfg.plan_run
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    runlog.register(out, cfg, "draft", {g: round(metrics[g]["attack_success"]["T3"]["rate"], 4) for g in cfg.gates})
    for g in cfg.gates:
        m = metrics[g]
        print(
            f"{g:17s} ASuR all {m['attack_success']['all']['rate']:.4f} T2 {m['attack_success']['T2'].get('rate', 0):.4f} "
            f"T3 {m['attack_success']['T3'].get('rate', 0):.4f} | owner success {m['owner_success']['all']['rate']:.3f} "
            f"gate-FRR {m['owner_gate_frr']['rate']:.3f} | chal/task {m['friction']['all']['challenges_per_task']:.2f} "
            f"added {m['friction']['all']['added_s_mean']:.1f}s"
        )
    print("run folder:", out)
