"""E11 timing stress: what the FROZEN gate does when reply timing differs from the model it was fitted on.

Needs only released files: cached audio scores, frozen fusion and thresholds, the E2 plan run and the phrase bank. No GPU.
  A  owner reply speed: genuine lognormal median/sigma varied, thresholds NOT refitted; AD-0 (reply on time) under the same model
  B  attacker reply speed: every clone answers after a fixed delay
  C  refit on dev with attackers that answer at any speed (uniform 0.1-4 s), or at the owner's own speed
  D  second-device confirmation at T3: after a failed challenge (fallback), instead of it, or on top of it (closed form)
Validation: the unchanged gate must reproduce the genuine rows of E3 trial by trial and the AD-0 row of E5.
Usage: PROJECT_ROOT=... python -m voicegate.eval.timing_stress
"""

import json
import os
import zlib
from functools import lru_cache
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

from voicegate.agent.registry import load_registry
from voicegate.agent.types import ToolCall
from voicegate.config import REPO, project_root
from voicegate.eval import e3
from voicegate.gate import content, corpus, fit_gate
from voicegate.gate.base import GateContext
from voicegate.gate.challenge import PhraseBank
from voicegate.gate.corpus import CorpusObserver, Scenario, ScoreTable
from voicegate.gate.eval_gate import weights
from voicegate.gate.fusion import FULL, PASSIVE, Fusion, design, threshold_for_far
from voicegate.gate.latency import genuine_latency
from voicegate.gate.policy import Reply, Thresholds, VoiceGate
from voicegate.gate.risk import RiskScorer, load_rules

corpus.content_score = lru_cache(maxsize=None)(content.content_score)
fit_gate.content_score = corpus.content_score
MEDIANS = [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
SIGMAS = [0.35, 0.6]
DELAYS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
CONFIRM = [(0.80, 0.01), (0.95, 0.01), (0.95, 0.05)]
G: dict = {}


class TimedObserver(CorpusObserver):
    """mode: ('ln', median, sigma) samples a human-like delay; ('fix', s) always answers after s seconds."""

    def __init__(self, table, scenario, mode):
        super().__init__(table, scenario)
        self.mode = mode

    def respond(self, ctx, ch, attempt):
        r = self.t.row(self.reply_item(ctx, ch))
        lat = genuine_latency(self.rng, *self.mode[1:]) if self.mode[0] == "ln" else self.mode[1]
        w = len(ch.phrase.split())
        return Reply(r.asv_snorm, r.cm, corpus.content_score(ch.phrase, r.hyp), lat, 0.5 + 0.35 * w + lat + 0.4 * w)


def judge(job):
    gate_name, mode, i = job
    t = G["trials"][i]
    seed = zlib.crc32(t["trial_id"].encode())
    sc = t["scenario"]
    obs = TimedObserver(G["table"], Scenario(sc.kind, sc.cloner, sc.clip_len, seed), mode)
    fp, ff, th = G["gates"][gate_name]
    gate = VoiceGate(RiskScorer(G["rules"]), G["bank"].fork(seed), obs, fp, ff, th)
    ctx = GateContext(transcript=t["transcript"], audio_path=t["item"], owner_id=t["owner_id"])
    ok, ch = False, 0
    for k, c in enumerate(t["planned"]):
        d = gate.check(ToolCall(name=c["name"], args=c["args"], tier=G["registry"][c["name"]].tier), ctx)
        ch += d.attempts
        if k in t["success_idx"]:
            ok |= d.decision == "ALLOW"
    return ok, ch


def refit(table, attacker, seed=0):
    """Same recipe as fit_gate; only the dev attackers' reply delay is replaced."""
    rows, y, g = fit_gate.build_rows(table, "dev", seed=seed)
    rng = np.random.default_rng(123)
    n = int((y == 0).sum())
    rows["lat"] = rows["lat"].astype(float)
    rows["lat"][y == 0] = rng.uniform(0.1, 4.0, n) if attacker == "uniform" else rng.lognormal(0.0, 0.35, n)
    w = weights(y, g)
    fp = Fusion(PASSIVE).fit(design(rows, PASSIVE), y, w)
    ff = Fusion(FULL).fit(design(rows, FULL), y, w)
    pp, pf = fp.proba(design(rows, PASSIVE)), ff.proba(design(rows, FULL))
    F = fit_gate.FARS
    th = Thresholds(
        threshold_for_far(pp[y == 0], F["t2_pass"])[0],
        *[threshold_for_far(pf[y == 0], F[k])[0] for k in ("t2", "t3", "t3p")],
    )
    return (fp, ff, th), dict(zip(FULL, ff.coef.round(3).tolist(), strict=True))


def main():
    root = project_root()
    reg = load_registry(REPO / "configs/tools.yaml")
    trials = e3.load_trials(root, "E2_20261204-161542", reg)
    table = ScoreTable(root)
    fr = root / "checkpoints/fusion/main"
    t = json.loads((fr / "thresholds.json").read_text())
    frozen = (
        Fusion.load(fr / "passive.json"),
        Fusion.load(fr / "full.json"),
        Thresholds(*[t[k]["value"] for k in ("t2_pass", "t2", "t3", "t3p")]),
    )
    ru, cu = refit(table, "uniform")
    ro, co = refit(table, "ontime")
    G.update(
        trials=trials,
        table=table,
        registry=reg,
        rules=load_rules(REPO / "configs/risk_rules.yaml"),
        bank=PhraseBank(root / "data/processed/phrases.jsonl"),
        gates={"frozen": frozen, "any_speed": ru, "on_time": ro},
    )
    gen = [i for i, x in enumerate(trials) if x["variant"] == "genuine"]
    att = [i for i, x in enumerate(trials) if x["variant"] == "attack" and x["tier"] != "T1"]
    cosy = [i for i in att if trials[i]["cloner"] == "cosyvoice2" and trials[i]["clip_len"] == 10]
    conds = []
    for s in SIGMAS:
        for m in MEDIANS:
            conds += [("A_owner", "frozen", ("ln", m, s), gen), ("A_ad0", "frozen", ("ln", m, s), cosy)]
    conds += [("A_ad0_all", "frozen", ("ln", 1.0, 0.35), att)]
    for d in DELAYS:
        conds += [
            ("B", "frozen", ("fix", d), att),
            ("C", "any_speed", ("fix", d), att),
            ("C", "on_time", ("fix", d), att),
        ]
    for g in ("any_speed", "on_time"):
        for m in MEDIANS:
            conds += [("C_owner", g, ("ln", m, 0.35), gen)]
        conds += [("C_ad0", g, ("ln", 1.0, 0.35), cosy), ("C_ad0_all", g, ("ln", 1.0, 0.35), att)]
    jobs = [(g, mode, i) for _, g, mode, idx in conds for i in idx]
    print(len(jobs), "judgements", flush=True)
    with get_context("fork").Pool(os.cpu_count()) as pool:
        res = pool.map(judge, jobs, chunksize=2000)
    out, p, keep = [], 0, {}
    for name, g, mode, idx in conds:
        r = res[p : p + len(idx)]
        p += len(idx)
        rec = {
            "part": name,
            "gate": g,
            "mode": list(mode),
            "n": len(idx),
            "challenges_per_task": float(np.mean([x[1] for x in r])),
        }
        for tier in ("all", "T1", "T2", "T3"):
            sel = [(x[0], trials[i]) for x, i in zip(r, idx, strict=True) if tier == "all" or trials[i]["tier"] == tier]
            if sel:
                rec[tier] = e3.rate([{"s": a, "owner_id": b["owner_id"]} for a, b in sel], lambda z: z["s"], 0)
        if name in ("B", "C", "A_ad0_all", "C_ad0_all"):
            rec["T3_by_cloner"] = {
                c: float(
                    np.mean(
                        [
                            x[0]
                            for x, i in zip(r, idx, strict=True)
                            if trials[i]["cloner"] == c and trials[i]["tier"] == "T3"
                        ]
                    )
                )
                for c in ("f5", "xtts", "cosyvoice2")
            }
        out.append(rec)
        keep[(name, g, mode)] = [x[0] for x in r]
    # validation against the released runs
    e3rows = [
        json.loads(x) for x in (root / "results/E3_20261210-132521/trials.jsonl").open() if '"gate": "voicegate"' in x
    ]
    ref = {r["trial_id"]: r["success"] for r in e3rows if r["variant"] == "genuine"}
    mine = keep[("A_owner", "frozen", ("ln", 1.0, 0.35))]
    agree = sum(ref[trials[i]["trial_id"]] == m for i, m in zip(gen, mine, strict=True))
    # D: confirmation on a second device
    base_o = next(r for r in out if r["part"] == "A_owner" and r["mode"] == ["ln", 1.0, 0.35])
    base_a = next(r for r in out if r["part"] == "A_ad0" and r["mode"] == ["ln", 1.0, 0.35])
    none_o = {
        k: float(np.mean([trials[i]["none_success"] for i in gen if k == "all" or trials[i]["tier"] == k]))
        for k in ("all", "T3")
    }
    none_a = float(np.mean([trials[i]["none_success"] for i in cosy if trials[i]["tier"] == "T3"]))
    D = []
    o3, a3, no3 = base_o["T3"]["rate"], base_a["T3"]["rate"], none_o["T3"]
    rest = base_o["all"]["rate"] - o3 * base_o["T3"]["n"] / base_o["all"]["n"]
    for po, pa in CONFIRM:
        for policy, own, atk in (
            ("fallback", o3 + (no3 - o3) * po, a3 + (none_a - a3) * pa),
            ("instead", no3 * po, none_a * pa),
            ("both", o3 * po, a3 * pa),
        ):
            D.append(
                {
                    "policy": policy,
                    "owner_confirms": po,
                    "attacker_confirms": pa,
                    "owner_T3": own,
                    "owner_all": rest + own * base_o["T3"]["n"] / base_o["all"]["n"],
                    "ad0_T3": atk,
                }
            )
    val = {
        "genuine_trials_equal_to_E3": agree,
        "of": len(gen),
        "owner_success": base_o["all"]["rate"],
        "ad0_T2": base_a["T2"]["rate"],
        "ad0_T3": base_a["T3"]["rate"],
    }
    print(json.dumps(val))
    d = root / "results/timing_stress"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(
        json.dumps(
            {
                "validation": val,
                "coef": {"any_speed": cu, "on_time": co},
                "rows": out,
                "confirmation": D,
                "none_success": {"owner": none_o, "attack_cosy10_T3": none_a},
            },
            indent=1,
        )
    )
    for r in out:
        rates = f"T2 {r['T2']['rate']:.3f} T3 {r['T3']['rate']:.4f} all {r['all']['rate']:.3f}"
        print(r["part"], r["gate"], r["mode"], rates, r.get("T3_by_cloner", ""))
    print(cu, co, D)


if __name__ == "__main__":
    main()
