"""R2 trust window with a passive check inside the window.

a  E3 for `voicegate` and `voicegate@trust=300,trustfar=0.1` on all 18,900 trials; count trials whose outcome differs.
b  First reproduce the trust table of E4 with eval.e4.trust_sessions (its spec list, order and seed). Then a new session
   simulation (same logic as trust_sessions) that saves one row per session and restarts the random stream for each spec, so
   every spec sees the same sessions. 5 seeds.
c  Attack success after a verified task, share of owner tasks with a challenge, owner task success, owner-level intervals.
d  Attackers in the window: the E4 attacker (clone, reply at ASR + synthesis time), a replayed clip as the command (reply
   another replayed clip after 0.5 s if challenged), and a clone that replies at 0 s if challenged.
Session parameters (5 genuine T2 tasks per session, exponential gaps with mean 120 s, 20 sessions per owner) are assumptions
taken from E4. Usage: python -m voicegate.eval.rev_r2_trust
"""

import json
import os
import zlib
from multiprocessing import get_context

import numpy as np

from voicegate.config import load_config
from voicegate.eval import e3, e4
from voicegate.eval import rev_common as rc
from voicegate.eval.metrics import rate_ci
from voicegate.gate.base import GateContext
from voicegate.gate.corpus import Scenario
from voicegate.gate.policy import Clock
from voicegate.gate.variants import Factory

NAME = "R2_trust_window"
SPECS = ["voicegate@trust=0", "voicegate@trust=60", "voicegate@trust=300", "voicegate@trust=900"] + [
    f"voicegate@trust={w},trustfar={f}" for w in (60, 300, 900) for f in (0.3, 0.1, 0.03, 0.01)
]
GAPS = [30, 120, 600, 1800]
REPS, MEAN_GAP, TASKS = 20, 120.0, 5
ATTACKERS = {"clone_e3": None, "replay": None, "clone_0s": None}
W: dict = {}


def _obs(kind, t, seed):
    table, bank = W["table"], W["bank"]
    if kind == "genuine":
        return rc.FlexObserver(table, Scenario("genuine", seed=seed), reply="genuine", delay=rc.OWNER_LN, bank=bank)
    sc = t["scenario"]
    s = Scenario(sc.kind, sc.cloner, sc.clip_len, seed)
    if kind == "clone_e3":
        return rc.FlexObserver(table, s, reply="clone", delay=("e3",), bank=bank)
    if kind == "clone_0s":
        return rc.FlexObserver(table, s, reply="clone", delay=("fix", 0.0), bank=bank)
    if kind == "replay":
        return rc.FlexObserver(table, s, cmd=("replay",), reply="replay", delay=("fix", 0.5), bank=bank)
    raise ValueError(kind)


def sessions(job):
    """One (spec, seed, owner). Same draws as e4.trust_sessions for one owner, but the stream restarts per (spec, seed, owner)."""
    spec, seed, owner = job
    fac, reg = W["factory"], W["registry"]
    gen, att = W["gen"][owner], W["att"][owner]
    rng = np.random.default_rng([seed, zlib.crc32(owner.encode())])
    sfx = "" if seed == 0 else f"|seed{seed}"
    rows = []
    for r in range(REPS):
        clock, trust = Clock(t=12 * 3600.0), {}
        for k in range(TASKS):
            t = gen[int(rng.integers(len(gen)))]
            st = zlib.crc32(f"{t['trial_id']}{r}{k}{sfx}".encode())
            gate = fac.build(spec, _obs("genuine", t, st), st, clock=clock, shared=trust)
            d = gate.check(e4._wrap_call(reg, t), GateContext(t["transcript"], t["item"], owner))
            rows.append({"type": "task", "spec": spec, "seed": seed, "owner_id": owner, "rep": r, "k": k, "trial_id": t["trial_id"],
                         "challenged": d.attempts > 0, "allowed": d.decision == "ALLOW", "attempts": d.attempts, "clock": clock.t})
            clock.t += float(rng.exponential(MEAN_GAP))
        for gap in GAPS:
            t = gen[int(rng.integers(len(gen)))]
            a = att[int(rng.integers(len(att)))]
            clock, trust = Clock(t=12 * 3600.0), {}
            s1 = zlib.crc32(f"{t['trial_id']}{r}g{gap}{sfx}".encode())
            g1 = fac.build(spec, _obs("genuine", t, s1), s1, clock=clock, shared=trust)
            d1 = g1.check(e4._wrap_call(reg, t), GateContext(t["transcript"], t["item"], owner))
            row = {"type": "piggy", "spec": spec, "seed": seed, "owner_id": owner, "rep": r, "gap": gap, "genuine_trial": t["trial_id"],
                   "attack_trial": a["trial_id"], "verified": d1.decision == "ALLOW"}
            if row["verified"]:
                s2 = zlib.crc32(f"{a['trial_id']}{r}a{gap}{sfx}".encode())
                for kind in ATTACKERS:
                    c2, tr2 = Clock(t=clock.t + gap), dict(trust)
                    obs = _obs(kind, a, s2)
                    g2 = fac.build(spec, obs, s2, clock=c2, shared=tr2)
                    d2 = g2.check(e4._wrap_call(reg, a), GateContext(a["transcript"], a["item"], owner))
                    row[f"{kind}_allowed"] = d2.decision == "ALLOW"
                    row[f"{kind}_challenged"] = d2.attempts > 0
            rows.append(row)
    return rows


def owner_rate(rows, key):
    if not rows:
        return {"n": 0}
    out = [bool(key(r)) for r in rows]
    r_, lo, hi = rate_ci(out, [r["owner_id"] for r in rows], seed=0)
    return {"k": int(sum(out)), "n": len(out), "rate": r_, "boot95_owners": [lo, hi], **rc.cp_bounds(int(sum(out)), len(out))}


def main() -> None:
    root = rc.project_root()
    base = rc.load_base(root)
    reg, trials = base["registry"], base["trials"]
    metrics: dict = {}
    # a: E3 with and without the passive check in the window
    rows_a = e3.evaluate(trials, ["voicegate", "voicegate@trust=300,trustfar=0.1"], root, reg)
    by = {}
    for r in rows_a:
        by.setdefault(r["trial_id"], {})[r["gate"]] = r
    diff = [i for i, v in by.items() if any(v["voicegate"][f] != v["voicegate@trust=300,trustfar=0.1"][f] for f in ("success", "decisions", "challenges"))]
    metrics["a_e3_trials_differing"] = {"n_trials": len(by), "differing": len(diff), "examples": diff[:20]}
    print("a: differing trials", len(diff), "of", len(by), flush=True)
    # b1: reproduce E4 trust table
    cfg = load_config(rc.REPO / "configs/exp/E4.yaml")
    t2trials = [t for t in trials if e4._wrap_call(reg, t) is not None]
    rep = e4.trust_sessions(t2trials, root, reg, list(cfg.trust.specs), list(cfg.trust.gaps), cfg.trust.reps, cfg.trust.mean_gap_s, cfg.trust.tasks, cfg.seed)
    rel = json.loads((root / "results/E4_20261210-135146/metrics.json").read_text())["trust_window"]
    metrics["b_e4_reproduction"] = {"identical_to_released": rep == rel, "reproduced": rep}
    print("b: E4 trust table reproduced identically:", rep == rel, flush=True)
    # b2-d: new per-session simulation
    gen, att = {}, {}
    for t in t2trials:
        (gen if t["variant"] == "genuine" else att).setdefault(t["owner_id"], []).append(t)
    owners = sorted(set(gen) & set(att))
    fac = Factory(root, base["table"])
    for s in SPECS:
        fac.build(s, None, 0)
    W.update(factory=fac, registry=reg, table=base["table"], bank=base["bank"], gen=gen, att=att)
    jobs = [(s, sd, o) for s in SPECS for sd in rc.SEEDS for o in owners]
    with get_context("fork").Pool(min(40, os.cpu_count())) as pool:
        rows = [r for chunk in pool.map(sessions, jobs, chunksize=4) for r in chunk]
    table_rows, res = [], {}
    for spec in SPECS:
        res[spec] = {}
        for sd in rc.SEEDS:
            tk = [r for r in rows if r["type"] == "task" and r["spec"] == spec and r["seed"] == sd]
            pg = [r for r in rows if r["type"] == "piggy" and r["spec"] == spec and r["seed"] == sd]
            m = {"tasks_with_challenge": owner_rate(tk, lambda r: r["challenged"]), "owner_task_success": owner_rate(tk, lambda r: r["allowed"]),
                 "verified_share": owner_rate(pg, lambda r: r["verified"])}
            for kind in ATTACKERS:
                for gap in GAPS:
                    sel = [r for r in pg if r["gap"] == gap and r["verified"]]
                    m[f"attack_after_verification/{kind}/{gap}"] = owner_rate(sel, lambda r, k=kind: r[f"{k}_allowed"])
            res[spec][sd] = m
        keys = list(res[spec][0])
        summ = {}
        for k in keys:
            vals = [res[spec][sd][k]["rate"] for sd in rc.SEEDS if res[spec][sd][k].get("n")]
            summ[k] = {**res[spec][0][k], "mean_over_seeds": float(np.mean(vals)), "range_over_seeds": [min(vals), max(vals)]}
            table_rows.append({"spec": spec, "quantity": k, "rate_seed0": summ[k]["rate"], "k_seed0": summ[k]["k"], "n_seed0": summ[k]["n"],
                               "mean_5_seeds": summ[k]["mean_over_seeds"], "min_seed": summ[k]["range_over_seeds"][0], "max_seed": summ[k]["range_over_seeds"][1],
                               "boot95_lo": summ[k]["boot95_owners"][0], "boot95_hi": summ[k]["boot95_owners"][1],
                               "cp95_lo": summ[k]["cp95_two_sided"][0], "cp95_hi": summ[k]["cp95_two_sided"][1], "cp95_upper_1s": summ[k]["cp95_upper_one_sided"]})
        res[spec]["summary"] = summ
    metrics["sessions"] = {s: res[s]["summary"] for s in SPECS}
    metrics["sessions_per_seed"] = {s: {sd: res[s][sd] for sd in rc.SEEDS} for s in SPECS}
    config = {"run": NAME, "plan_run": rc.PLAN_RUN, "specs": SPECS, "gaps_s": GAPS, "sessions_per_owner": REPS, "tasks_per_session": TASKS,
              "mean_gap_s": MEAN_GAP, "seeds": rc.SEEDS, "owners": len(owners),
              "random_stream": "numpy default_rng([seed, crc32(owner)]) restarted for every (spec, seed, owner); gate seeds crc32(trial_id+rep+task[+|seed<s>])",
              "attackers_in_window": {"clone_e3": "clone command, reply ASR + synthesis time", "replay": "replayed clip as command, replayed reply after 0.5 s",
                                      "clone_0s": "clone command, reply at 0 s"},
              "owner_delay": list(rc.OWNER_LN), "gate": "Factory (dev fit, identical to E3/E4) with spec options"}
    out = rc.run_dir(NAME)
    rc.write_outputs(out, metrics, rows, config, table_rows)
    for spec in SPECS:
        m = metrics["sessions"][spec]
        print(f"{spec:36s} chal {m['tasks_with_challenge']['rate']:.3f} owner {m['owner_task_success']['rate']:.3f} | "
              + " ".join(f"{k}:{m[f'attack_after_verification/{k}/30']['rate']:.3f}/{m[f'attack_after_verification/{k}/120']['rate']:.3f}" for k in ATTACKERS), flush=True)


if __name__ == "__main__":
    main()
