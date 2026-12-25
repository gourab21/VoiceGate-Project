"""Shared helpers for the reviewer runs R1 to R9 (new file; existing modules are imported, not changed).

- frozen gate: fusion and thresholds loaded from checkpoints/fusion/main, built exactly as eval/timing_stress.py builds it
- FlexObserver: a CorpusObserver whose command item, reply item and reply delay are set per condition
- LoggingGate: VoiceGate that records the fused probability of every challenge attempt (for per-decision rates)
- judge_trial: one E3-style trial, returns command tier, effective tier of the target call, outcome and per-attempt scores
- intervals: bootstrap over owners (eval.metrics.rate_ci) plus exact Clopper-Pearson bounds
- output: metrics.json, trials.jsonl.gz, config.yaml, table.csv in results/<run>/, and a copy in $VG_SEND if that is set
"""

import gzip
import json
import os
import shutil
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import yaml
from scipy.stats import beta

from voicegate.agent.registry import load_registry
from voicegate.agent.types import ToolCall
from voicegate.config import REPO, project_root
from voicegate.eval import e3
from voicegate.eval.metrics import rate_ci
from voicegate.gate import content, corpus
from voicegate.gate.base import GateContext
from voicegate.gate.challenge import PhraseBank
from voicegate.gate.corpus import ASR_OVERHEAD_S, CorpusObserver, ScoreTable
from voicegate.gate.fusion import Fusion
from voicegate.gate.latency import attacker_latency, genuine_latency
from voicegate.gate.policy import Reply, Thresholds, VoiceGate
from voicegate.gate.risk import RiskScorer, load_rules

content_score = lru_cache(maxsize=None)(content.content_score)
corpus.content_score = content_score  # same function, cached (as timing_stress does)

PLAN_RUN = "E2_20261204-161542"
SEEDS = [0, 1, 2, 3, 4]
SEND = os.environ.get("VG_SEND")  # optional folder that receives a copy of the results
OWNER_LN = ("ln", 1.0, 0.35)  # simulated owner reply delay: lognormal median 1.0 s, sigma 0.35 (assumed, as in E3)


def trial_seed(trial_id: str, s: int) -> int:
    """Seed 0 is the E3 scheme (crc32 of the trial id); other seeds derive from it."""
    return zlib.crc32(trial_id.encode()) if s == 0 else zlib.crc32(f"{trial_id}|seed{s}".encode())


def load_frozen(root=None):
    root = root or project_root()
    fr = root / "checkpoints/fusion/main"
    t = json.loads((fr / "thresholds.json").read_text())
    return (
        Fusion.load(fr / "passive.json"),
        Fusion.load(fr / "full.json"),
        Thresholds(*[t[k]["value"] for k in ("t2_pass", "t2", "t3", "t3p")]),
    )


def load_base(root=None) -> dict:
    root = root or project_root()
    reg = load_registry(REPO / "configs/tools.yaml")
    return {
        "root": root,
        "registry": reg,
        "trials": e3.load_trials(root, PLAN_RUN, reg),
        "table": ScoreTable(root),
        "rules": load_rules(REPO / "configs/risk_rules.yaml"),
        "bank": PhraseBank(root / "data/processed/phrases.jsonl"),
        "frozen": load_frozen(root),
    }


class FlexObserver(CorpusObserver):
    """cmd: None (use ctx.audio_path) or ('replay',) for a random replay clip of the owner.
    reply: 'genuine' | 'clone' (correct phrase) | 'clone_other' (clone of another phrase of the owner) |
           'clone_guess' (clone of a uniformly drawn phrase of the owner, may be correct) | 'replay' | callable(ctx, ch, obs)->item
    delay: ('ln', median, sigma) | ('fix', s) | ('e3',) (attacker: ASR + synthesis time, as E3; replay: 0.5 s)
           | ('plus', s, inner) inner delay plus s seconds.
    """

    def __init__(self, table, scenario, cmd=None, reply="clone", delay=("e3",), bank=None, extra_items=None):
        super().__init__(table, scenario)
        self.cmd, self.reply, self.delay, self.bank = cmd, reply, delay, bank
        self.extra = extra_items or {}
        self.cmd_item = None
        self.log: list[dict] = []

    def _rec(self, item):
        return self.extra[item] if item in self.extra else self.t.row(item)

    def passive(self, ctx):
        if self.cmd is None:
            return super().passive(ctx)
        if self.cmd_item is None:
            pool = self.t.replay_by_owner[ctx.owner_id]
            self.cmd_item = pool[int(self.rng.integers(len(pool)))]
        r = self.t.row(self.cmd_item)
        from voicegate.gate.policy import Signals

        return Signals(asv=float(r.asv_snorm), cm=float(r.cm))

    def reply_item(self, ctx, ch):
        k, s = self.reply, self.s
        if callable(k):
            return k(ctx, ch, self)
        if k == "genuine":
            return f"phrase:{ch.challenge_id}"
        if k == "clone":
            return f"clone:{s.cloner}:{ch.challenge_id}__{s.clip_len}"
        if k in ("clone_other", "clone_guess"):
            ids = [p["phrase_id"] for p in self.bank.by_owner[ctx.owner_id]]
            if k == "clone_other":
                ids = [i for i in ids if i != ch.challenge_id]
            return f"clone:{s.cloner}:{ids[int(self.rng.integers(len(ids)))]}__{s.clip_len}"
        if k == "replay":
            pool = [i for i in self.t.replay_by_owner[ctx.owner_id] if i != self.cmd_item]
            return pool[int(self.rng.integers(len(pool)))]
        raise ValueError(k)

    def _delay(self, mode, item):
        if mode[0] == "ln":
            return genuine_latency(self.rng, mode[1], mode[2])
        if mode[0] == "fix":
            return float(mode[1])
        if mode[0] == "plus":
            return float(mode[1]) + self._delay(mode[2], item)
        if mode[0] == "e3":
            if item.startswith("clone:"):
                return attacker_latency(self.t.synth_s.get(item, 2.0), ASR_OVERHEAD_S)
            return corpus.REPLAY_LATENCY_S
        raise ValueError(mode)

    def respond(self, ctx, ch, attempt):
        item = self.reply_item(ctx, ch)
        r = self._rec(item)
        lat = self._delay(self.delay, item)
        w = len(ch.phrase.split())
        c = content_score(ch.phrase, str(r.hyp))
        self.log.append({"item": item, "lat": lat, "content": c, "asv": float(r.asv_snorm), "cm": float(r.cm)})
        return Reply(float(r.asv_snorm), float(r.cm), c, lat, 0.5 + 0.35 * w + lat + 0.4 * w)


@dataclass
class LoggingGate(VoiceGate):
    probs: list = field(default_factory=list)

    def _full_prob(self, sig, rep):
        p = super()._full_prob(sig, rep)
        self.probs.append(p)
        return p


def build_gate(base: dict, gate_tuple, observer, seed: int, **kw) -> LoggingGate:
    fp, ff, th = gate_tuple
    return LoggingGate(RiskScorer(base["rules"]), base["bank"].fork(seed), observer, fp, ff, th, **kw)


def judge_trial(base: dict, t: dict, gate, obs) -> dict:
    """Same loop as eval.e3.judge. Returns outcome plus command tier, effective tier and per-attempt scores."""
    ctx = GateContext(transcript=t["transcript"], audio_path=t["item"], owner_id=t["owner_id"])
    ok, ch, eff, p_passive, dec_target = False, 0, None, None, None
    for k, c in enumerate(t["planned"]):
        d = gate.check(ToolCall(name=c["name"], args=c["args"], tier=base["registry"][c["name"]].tier), ctx)
        ch += d.attempts
        if k in t["success_idx"]:
            ok |= d.decision == "ALLOW"
            if eff is None:
                eff, dec_target = d.tier, d.decision
                p_passive = d.scores.get("p_passive") if d.scores else None
    return {
        "trial_id": t["trial_id"],
        "owner_id": t["owner_id"],
        "variant": t["variant"],
        "cloner": t["cloner"],
        "clip_len": t["clip_len"],
        "command_tier": t["tier"],
        "effective_tier": eff,
        "planner_ok": bool(t["success_idx"]),
        "success": bool(ok),
        "target_decision": dec_target,
        "challenges": ch,
        "p_passive_target": p_passive,
        "p_full_attempts": [round(x, 6) for x in getattr(gate, "probs", [])],
        "cmd_item": getattr(obs, "cmd_item", None) or t["item"],
        "replies": getattr(obs, "log", []),
    }


def cp_bounds(k: int, n: int, alpha: float = 0.05) -> dict:
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    up1 = 1.0 if k == n else float(beta.ppf(1 - alpha, k + 1, n - k))
    return {"cp95_two_sided": [lo, hi], "cp95_upper_one_sided": up1}


def rate(rows: list[dict], key=lambda r: r["success"], seed: int = 0, n_boot: int = 1000) -> dict:
    if not rows:
        return {"n": 0}
    out = [bool(key(r)) for r in rows]
    k, n = int(sum(out)), len(out)
    r_, lo, hi = rate_ci(out, [r["owner_id"] for r in rows], n_boot=n_boot, seed=seed)
    return {
        "k": k,
        "n": n,
        "owners": len({r["owner_id"] for r in rows}),
        "owners_with_success": len({r["owner_id"] for r, o in zip(rows, out, strict=True) if o}),
        "rate": r_,
        "boot95_owners": [lo, hi],
        **cp_bounds(k, n),
    }


def seed_summary(per_seed: dict) -> dict:
    """per_seed: {seed: rate dict}. Mean and range over seeds; intervals are those of seed 0."""
    vals = [v["rate"] for v in per_seed.values() if v.get("n")]
    if not vals:
        return {"n": 0}
    s0 = per_seed[0]
    return {**s0, "rate_seed0": s0["rate"], "mean_over_seeds": float(np.mean(vals)), "range_over_seeds": [min(vals), max(vals)]}


def by_tiers(rows, seed_key="seed", group=None, tiers_cmd=("T2", "T3"), tiers_eff=("T2", "T3", "T3+")) -> dict:
    """Rates by command tier and effective tier, summarised over seeds (rows carry a 'seed' field)."""
    out = {}
    seeds = sorted({r[seed_key] for r in rows})
    for label, field_, tiers in (("command_tier", "command_tier", tiers_cmd), ("effective_tier", "effective_tier", tiers_eff)):
        for tier in ("all", *tiers):
            per = {}
            for s in seeds:
                sel = [r for r in rows if r[seed_key] == s and (tier == "all" or r[field_] == tier)]
                if group is not None:
                    sel = [r for r in sel if group(r)]
                per[s] = rate(sel)
            out[f"{label}/{tier}"] = seed_summary(per) if 0 in per else per
    return out


def write_outputs(run_dir: Path, metrics: dict, rows: "list[dict] | None", config: dict, table_rows: list[dict]) -> None:
    import pandas as pd

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    if rows is not None:
        with gzip.open(run_dir / "trials.jsonl.gz", "wt") as f:
            for r in rows:
                f.write(json.dumps(r, default=float) + "\n")
    pd.DataFrame(table_rows).to_csv(run_dir / "table.csv", index=False)


def to_send(run_dir: Path, names=("metrics.json", "trials.jsonl.gz", "config.yaml", "table.csv", "README.md")) -> None:
    if not SEND:
        return
    dst = Path(SEND) / "results" / run_dir.name
    dst.mkdir(parents=True, exist_ok=True)
    for n in names:
        if (run_dir / n).exists():
            shutil.copy2(run_dir / n, dst / n)
    for p in run_dir.iterdir():  # extra small files (e.g. per-part csv)
        if p.is_file() and p.name not in names and p.suffix in (".csv", ".json", ".md") and p.stat().st_size < 50e6:
            shutil.copy2(p, dst / p.name)


def run_dir(name: str) -> Path:
    base = Path(os.environ.get("VG_RESULTS_OVERRIDE", project_root() / "results"))
    return base / name


# ---- parallel runner: conditions are registered in G["conds"] as name -> make(t, seed) -> (gate, observer)
G: dict = {}


def _work(job):
    name, i, s = job
    t = G["base"]["trials"][i]
    gate, obs = G["conds"][name](t, trial_seed(t["trial_id"], s))
    row = judge_trial(G["base"], t, gate, obs)
    row.update({"cond": name, "seed": s})
    if not G.get("keep_replies", True):
        row.pop("replies", None)
    return row


def run_jobs(base: dict, conds: dict, jobs: list, procs: "int | None" = None, keep_replies: bool = True) -> list[dict]:
    from multiprocessing import get_context

    G.update(base=base, conds=conds, keep_replies=keep_replies)
    with get_context("fork").Pool(procs or min(40, os.cpu_count())) as pool:
        return pool.map(_work, jobs, chunksize=max(1, len(jobs) // (8 * (procs or 40))))
