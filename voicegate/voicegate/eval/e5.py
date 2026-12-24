"""E5 adaptive attacker: AD-0 .. AD-3 against VoiceGate on T3 commands (CosyVoice2, 10 s reference), with MEASURED attacker latency.

The command stage uses the cloned command audio from VG-Clone (same trials as E3). The challenge stage uses the adaptive replies built
by `attacks/adaptive.py` and their measured latencies (data/adaptive/). Reported per level: attack success for the frozen gate, for the
gate without the latency feature and without each other signal (which signal stops the attacker), a sweep of a hard latency cutoff on the
gate without the latency feature, the attacker's latency distribution, and the genuine side (assumed lognormal) under the same
cutoffs. AD-3 covers a subset of owners (word-bank synthesis is slow).
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from voicegate import runlog
from voicegate.agent.registry import load_registry
from voicegate.config import REPO, project_root
from voicegate.eval import e3
from voicegate.gate.challenge import Challenge
from voicegate.gate.content import content_score
from voicegate.gate.corpus import CorpusObserver, Scenario
from voicegate.gate.latency import GENUINE_MEDIAN_S, GENUINE_SIGMA
from voicegate.gate.policy import Reply

LEVELS = {"AD-0": "ad0", "AD-1 (batch ASR)": "ad1_batch", "AD-1 (tail ASR)": "ad1_tail", "AD-2": "ad2", "AD-3": "ad3"}


def load_adaptive(root) -> tuple[dict, dict]:
    """(replies, latency): replies[(level, phrase_id)] = (asv, cm, hyp); latency[(level_variant, phrase_id)] in seconds."""
    d = root / "data/adaptive"
    sc = pd.read_csv(d / "scores.tsv", sep="\t", keep_default_na=False)
    replies = {(r.level, r.phrase_id): (float(r.asv_snorm), float(r.cm), str(r.hyp)) for r in sc.itertuples()}
    pt = {m["phrase_id"]: m for m in map(json.loads, (d / "prompt_timing.jsonl").read_text().splitlines())}
    first = {}
    for lvl in ("ad1", "ad2"):
        for line in (d / lvl / "timing.jsonl").read_text().splitlines():
            r = json.loads(line)
            first[(lvl, r["job_id"])] = r["first_chunk_s"]
    concat = {}
    if (d / "ad3/timing.jsonl").exists():
        concat = {
            m["job_id"]: m["concat_s"] for m in map(json.loads, (d / "ad3/timing.jsonl").read_text().splitlines())
        }
    lat: dict = {}
    for pid, m in pt.items():
        if ("ad1", pid) in first:
            lat[("ad1_batch", pid)] = m["asr_batch_s"] + first[("ad1", pid)]
            lat[("ad1_tail", pid)] = m["asr_tail_s"] + first[("ad1", pid)]
        if ("ad2", pid) in first:
            lat[("ad2", pid)] = first[("ad2", pid)]
        if pid in concat:
            lat[("ad3", pid)] = m["asr_tail_s"] + concat[pid]
    return replies, lat


class AdaptiveObserver(CorpusObserver):
    """Command stage from the corpus; challenge replies from the adaptive attacker (AD-0 uses the VG-Clone reply with a genuine-like latency)."""

    def __init__(self, table, scenario, level: str, replies: dict, lat: dict):
        super().__init__(table, scenario)
        self.level, self.replies, self.lat_map = level, replies, lat

    def respond(self, ctx, ch: Challenge, attempt: int) -> Reply:
        if self.level == "ad0":
            r = super().respond(ctx, ch, attempt)
            from voicegate.gate.latency import genuine_latency

            lat = genuine_latency(self.rng)
            return Reply(r.asv, r.cm, r.content, lat, r.added_s - r.lat + lat)
        key = {"ad1_batch": "ad1", "ad1_tail": "ad1"}.get(self.level, self.level)
        asv, cm, hyp = self.replies[(key, ch.challenge_id)]
        lat = self.lat_map[(self.level, ch.challenge_id)]
        words = len(ch.phrase.split())
        return Reply(asv, cm, content_score(ch.phrase, hyp), lat, 0.5 + 0.35 * words + lat + 0.4 * words)


def run(cfg: DictConfig) -> None:
    root = project_root()
    registry = load_registry(REPO / cfg.agent.tools)
    out = runlog.new_run(cfg, ["llm_main", "asr", "ecapa", "cosyvoice2", "kokoro"])
    replies, lat = load_adaptive(root)
    owners_by_level = {lv: {pid.rsplit("-p", 1)[0] for (v, pid) in lat if v == lv} for lv in {k for k, _ in lat}}
    base = [
        t
        for t in e3.load_trials(root, cfg.plan_run, registry)
        if t["variant"] == "genuine" or (t["cloner"] == "cosyvoice2" and t["clip_len"] == 10)
    ]
    specs = [
        "voicegate",
        "voicegate_-latency",
        "voicegate_-cm",
        "voicegate_-content",
        "voicegate_-asv",
        *[f"voicegate_-latency@latcut={c}" for c in cfg.cutoffs],
        *[f"voicegate@latcut={c}" for c in cfg.cutoffs],
    ]
    metrics: dict = {"cutoffs": list(cfg.cutoffs), "levels": {}}
    for name, lv in LEVELS.items():
        owners = None if lv == "ad0" else owners_by_level.get(lv, set())
        trials = [t for t in base if owners is None or t["owner_id"] in owners]
        if not trials:
            print(f"{name}: no data yet, skipped")
            continue

        def make(t, seed, lv=lv):
            sc = t["scenario"]
            if sc.kind == "genuine":
                return CorpusObserver(e3._G["table"], Scenario("genuine", seed=seed))
            return AdaptiveObserver(e3._G["table"], Scenario(sc.kind, sc.cloner, sc.clip_len, seed), lv, replies, lat)

        rows = e3.evaluate(trials, specs, root, registry, observer_factory=make)
        m = {g: e3.summarize([r for r in rows if r["gate"] == g], cfg.seed) for g in specs}
        vals = np.array([v for (k, _), v in lat.items() if k == lv]) if lv != "ad0" else None
        m["latency_s"] = (
            {
                "n": len(vals),
                "median": float(np.median(vals)),
                "p5": float(np.percentile(vals, 5)),
                "p95": float(np.percentile(vals, 95)),
                "values": vals.round(3).tolist(),
            }
            if vals is not None
            else "assumed genuine"
        )
        metrics["levels"][name] = m
        a = m["voicegate"]["attack_success"]
        print(
            f"{name:18s} n_trials {len(trials)}  ASuR T3 {a['T3'].get('rate', 0):.4f}  T2 {a['T2'].get('rate', 0):.4f}  "
            f"-latency T3 {m['voicegate_-latency']['attack_success']['T3'].get('rate', 0):.4f}  median latency "
            f"{m['latency_s']['median'] if isinstance(m['latency_s'], dict) else 'genuine-like'}"
        )
    rng = np.random.default_rng(0)
    g = GENUINE_MEDIAN_S * np.exp(GENUINE_SIGMA * rng.standard_normal(20000))
    metrics["genuine_latency"] = {
        "assumed": "lognormal",
        "median": GENUINE_MEDIAN_S,
        "sigma": GENUINE_SIGMA,
        "pass_rate_by_cutoff": {str(c): float((g <= c).mean()) for c in cfg.cutoffs},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    runlog.register(
        out, cfg, "draft", {k: v["voicegate"]["attack_success"]["T3"].get("rate") for k, v in metrics["levels"].items()}
    )
    print("run folder:", out)
