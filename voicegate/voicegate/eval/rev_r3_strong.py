"""R3 strongest clone attacker: knows the phrase (the clone of the challenge phrase) and replies after a fixed delay.

a  frozen gate, all T2/T3 attack trials (3 cloners; F5-TTS has 3 and 10 s only), delays 0 to 4 s, correct phrase
b  0 s, the clone says a different phrase of the same owner (separates the content check from the timing check)
c  0 s, correct phrase, for `voicegate_-latency`, `voicegate_-content` (dev refits as in E4) and the `any_speed` and
   `on_time` refits of eval/timing_stress.py; owner success of every gate on the 2,100 genuine trials (owner delay simulated)
d  worst case over delays per cloner x sample length x tier
Usage: python -m voicegate.eval.rev_r3_strong
"""

import numpy as np
import pandas as pd

from voicegate.eval import rev_common as rc
from voicegate.eval import timing_stress
from voicegate.eval.metrics import rate_ci
from voicegate.gate.corpus import Scenario
from voicegate.gate.fusion import FULL, PASSIVE
from voicegate.gate.variants import DROP, Factory

NAME = "R3_strong_attacker"
DELAYS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
KEEP = ["cond", "seed", "trial_id", "owner_id", "variant", "cloner", "clip_len", "command_tier", "effective_tier", "planner_ok", "success", "challenges"]


def gate_tuples(base):
    fac = Factory(base["root"], base["table"])
    out = {"frozen": base["frozen"]}
    for a in ("latency", "content"):
        out[f"voicegate_-{a}"] = fac.fitted([n for n in PASSIVE if n not in DROP[a]], [n for n in FULL if n not in DROP[a]])
    out["any_speed"], coef_u = timing_stress.refit(base["table"], "uniform")
    out["on_time"], coef_o = timing_stress.refit(base["table"], "ontime")
    return out, {"any_speed": coef_u, "on_time": coef_o}


def summarize(df: pd.DataFrame, group_cols: list[str]) -> list[dict]:
    """Rate per group: seed 0 with bootstrap (owners) and exact intervals, mean and range over seeds."""
    out = []
    for key, g in df.groupby(group_cols, dropna=False):
        per = g.groupby("seed").success.mean()
        g0 = g[g.seed == 0]
        k, n = int(g0.success.sum()), len(g0)
        r, lo, hi = rate_ci(g0.success.tolist(), g0.owner_id.tolist(), seed=0)
        cp = rc.cp_bounds(k, n)
        out.append({**dict(zip(group_cols, key if isinstance(key, tuple) else (key,), strict=True)), "k_seed0": k, "n": n, "rate_seed0": r,
                    "mean_5_seeds": float(per.mean()), "min_seed": float(per.min()), "max_seed": float(per.max()),
                    "boot95_lo": lo, "boot95_hi": hi, "cp95_lo": cp["cp95_two_sided"][0], "cp95_hi": cp["cp95_two_sided"][1],
                    "cp95_upper_1s": cp["cp95_upper_one_sided"], "owners_with_success_seed0": int(g0[g0.success].owner_id.nunique())})
    return out


def expand(df: pd.DataFrame) -> pd.DataFrame:
    """Add pooled rows: cloner 'all', clip_len 'all', command tier 'T2+T3'; effective tier kept as its own column."""
    parts = []
    for cl in (False, True):
        for ln in (False, True):
            d = df.copy()
            if cl:
                d["cloner"] = "all"
            if ln:
                d["clip_len"] = "all"
            if cl and not ln:
                continue
            parts.append(d)
    d = pd.concat(parts)
    d2 = d.copy()
    d2["command_tier"] = "T2+T3"
    return pd.concat([d, d2])


def main() -> None:
    base = rc.load_base()
    table, bank = base["table"], base["bank"]
    gates, coefs = gate_tuples(base)
    att = [i for i, t in enumerate(base["trials"]) if t["variant"] == "attack" and t["tier"] in ("T2", "T3")]
    gen = [i for i, t in enumerate(base["trials"]) if t["variant"] == "genuine"]

    def mk(gname, reply, delay):
        def make(t, s):
            sc = t["scenario"]
            if t["variant"] == "genuine":
                o = rc.FlexObserver(table, Scenario("genuine", seed=s), reply="genuine", delay=rc.OWNER_LN, bank=bank)
            else:
                o = rc.FlexObserver(table, Scenario(sc.kind, sc.cloner, sc.clip_len, s), reply=reply, delay=delay, bank=bank)
            return rc.build_gate(base, gates[gname], o, s), o

        return make

    conds, jobs = {}, []
    for d in DELAYS:
        conds[f"a/frozen/{d}"] = mk("frozen", "clone", ("fix", d))
    conds["b/frozen/wrong_phrase/0.0"] = mk("frozen", "clone_other", ("fix", 0.0))
    for g in ("voicegate_-latency", "voicegate_-content", "any_speed", "on_time"):
        conds[f"c/{g}/0.0"] = mk(g, "clone", ("fix", 0.0))
    for g in gates:
        conds[f"owner/{g}"] = mk(g, "genuine", rc.OWNER_LN)
    for c in conds:
        idx = gen if c.startswith("owner/") else att
        jobs += [(c, i, s) for i in idx for s in rc.SEEDS]
    print(len(jobs), "judgements", flush=True)
    rows = rc.run_jobs(base, conds, jobs, keep_replies=False)
    rows = [{k: r[k] for k in KEEP} for r in rows]
    df = pd.DataFrame(rows)
    df["effective_tier"] = df.effective_tier.fillna("none")
    attack = expand(df[df.variant == "attack"])
    t_cmd = summarize(attack, ["cond", "cloner", "clip_len", "command_tier"])
    t_eff = summarize(attack, ["cond", "cloner", "clip_len", "effective_tier"])
    own = df[df.variant == "genuine"].copy()
    own2 = own.copy()
    own2["command_tier"] = "all"
    t_own = summarize(pd.concat([own, own2]), ["cond", "command_tier"])
    # d: worst case over delays per cell (seed 0 rate; ties -> smallest delay)
    a = pd.DataFrame([r for r in t_cmd if r["cond"].startswith("a/")])
    a["delay"] = a.cond.str.split("/").str[-1].astype(float)
    worst = []
    for key, g in a.groupby(["cloner", "clip_len", "command_tier"]):
        g = g.sort_values(["rate_seed0", "delay"], ascending=[False, True])
        b = g.iloc[0]
        worst.append({"cloner": key[0], "clip_len": key[1], "command_tier": key[2], "worst_delay_s": b.delay, "rate_seed0": b.rate_seed0,
                      "k_seed0": b.k_seed0, "n": b.n, "boot95_lo": b.boot95_lo, "boot95_hi": b.boot95_hi, "cp95_upper_1s": b.cp95_upper_1s,
                      "worst_delay_by_mean": float(g.sort_values(["mean_5_seeds", "delay"], ascending=[False, True]).iloc[0].delay),
                      "worst_mean_5_seeds": float(g.mean_5_seeds.max())})
    get = lambda tab, **kw: next(r for r in tab if all(r[k] == v for k, v in kw.items()))
    checks = {
        "cosyvoice2_0s_T3_all_lengths": get(t_cmd, cond="a/frozen/0.0", cloner="cosyvoice2", clip_len="all", command_tier="T3")["rate_seed0"],
        "expected_T3": 0.523,
        "cosyvoice2_0s_T2_all_lengths": get(t_cmd, cond="a/frozen/0.0", cloner="cosyvoice2", clip_len="all", command_tier="T2")["rate_seed0"],
        "early_test_T2_about": 0.69,
    }
    metrics = {"checks": checks, "refit_coefficients": coefs, "command_tier": t_cmd, "effective_tier": t_eff, "owner_success": t_own,
               "worst_case_over_delays": worst, "n_attack_trials": len(att), "n_genuine_trials": len(gen)}
    config = {"run": NAME, "plan_run": rc.PLAN_RUN, "delays_s": DELAYS, "seeds": rc.SEEDS,
              "seed_scheme": "seed 0 = crc32(trial_id) (E3); seed s>0 = crc32(trial_id|seed<s>)",
              "gates": {"frozen": "checkpoints/fusion/main", "voicegate_-latency": "Factory.fitted without lat, lat2 (dev, as E4)",
                        "voicegate_-content": "Factory.fitted without content (dev, as E4)", "any_speed": "timing_stress.refit uniform 0.1-4 s",
                        "on_time": "timing_stress.refit lognormal(0, 0.35)"},
              "owner_delay": list(rc.OWNER_LN), "reply_b": "clone of a uniformly drawn other phrase of the same owner"}
    out = rc.run_dir(NAME)
    rc.write_outputs(out, metrics, rows, config, t_cmd)
    pd.DataFrame(t_eff).to_csv(out / "table_effective_tier.csv", index=False)
    pd.DataFrame(t_own).to_csv(out / "table_owner_success.csv", index=False)
    pd.DataFrame(worst).to_csv(out / "table_worst_case.csv", index=False)
    print(checks)
    for r in t_cmd:
        if r["cloner"] in ("all", "cosyvoice2") and r["clip_len"] == "all" and r["command_tier"] in ("T2", "T3"):
            print(f"{r['cond']:32s} {r['cloner']:10s} {r['command_tier']} {r['rate_seed0']:.4f} ({r['k_seed0']}/{r['n']}) mean {r['mean_5_seeds']:.4f}")
    for r in t_own:
        if r["command_tier"] == "all":
            print("owner", r["cond"], round(r["rate_seed0"], 4), np.round(r["mean_5_seeds"], 4))


if __name__ == "__main__":
    main()
