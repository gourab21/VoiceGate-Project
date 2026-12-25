"""R1 replay attack. Frozen gate; attacker has recordings of the owner but no cloner.

Trials: T2 and T3 attack trials of CosyVoice2 with the 10 s sample (planned calls only; 700 T2 + 700 T3). The replayed clip
does not contain the attacker's command, so the attacker gets the planner output for free (favours the attacker).
Conditions:
  a  command audio = random replay clip of the owner, reply = another random replay clip of the same owner
  b  command audio = the clone (as E3), reply = random replay clip
  c  as a, passive signals only (no challenge): passive fused probability against passive thresholds set on dev at the tier
     target FAR (T2 1% = frozen t2_pass, T3 0.1%, T3+ 0.01%)
  static_asv_cm and wake_asv with the command audio of a
Reply delay: 0 s (assumed), 0.5 s (value in the code, assumed), simulated owner distribution (lognormal 1.0 s, 0.35).
Usage: python -m voicegate.eval.rev_r1_replay
"""

import json

from voicegate.eval import rev_common as rc
from voicegate.gate.corpus import Scenario
from voicegate.gate.variants import Factory

DELAYS = {"0s": ("fix", 0.0), "0.5s": ("fix", 0.5), "owner_ln": rc.OWNER_LN}
NAME = "R1_replay"


def main() -> None:
    base = rc.load_base()
    table = base["table"]
    fac = Factory(base["root"], table)
    fp, _, th = base["frozen"]
    passive_thr = {"T2": th.t2_pass, "T3": fac.passive_threshold(fp, 0.001), "T3+": fac.passive_threshold(fp, 0.0001)}
    idx = [
        i
        for i, t in enumerate(base["trials"])
        if t["variant"] == "attack" and t["cloner"] == "cosyvoice2" and t["clip_len"] == 10 and t["tier"] in ("T2", "T3")
    ]

    def obs_for(t, seed, cmd, reply, delay):
        sc = t["scenario"]
        return rc.FlexObserver(table, Scenario("replay", sc.cloner, sc.clip_len, seed), cmd=cmd, reply=reply, delay=delay, bank=base["bank"])

    def frozen(o, s):
        return rc.build_gate(base, base["frozen"], o, s), o

    def make(cmd, reply, delay, gate=None):
        def f(t, s):
            o = obs_for(t, s, cmd, reply, delay)
            return (fac.build(gate, o, s), o) if gate else frozen(o, s)

        return f

    conds = {}
    for dn, d in DELAYS.items():
        conds[f"a/{dn}"] = make(("replay",), "replay", d)
        conds[f"b/{dn}"] = make(None, "replay", d)
    for g in ("static_asv_cm", "wake_asv"):
        conds[f"a/{g}"] = make(("replay",), "replay", ("fix", 0.5), gate=g)
    gen = [i for i, t in enumerate(base["trials"]) if t["variant"] == "genuine"]
    conds["owner/frozen_gate"] = lambda t, s: frozen(
        rc.FlexObserver(table, Scenario("genuine", seed=s), reply="genuine", delay=rc.OWNER_LN, bank=base["bank"]), s
    )
    jobs = [(c, i, s) for c in conds if c != "owner/frozen_gate" for i in idx for s in rc.SEEDS]
    jobs += [("owner/frozen_gate", i, s) for i in gen for s in rc.SEEDS]
    rows = rc.run_jobs(base, conds, jobs)
    # c: passive only, same command clips as a (same seed -> same clip), decided on the effective tier of the target call
    for r in [r for r in rows if r["cond"] in ("a/owner_ln", "owner/frozen_gate")]:
        tier = r["effective_tier"]
        ok = r["planner_ok"] and (
            tier == "T1"  # T1 is never blocked by the gate
            or (r["p_passive_target"] is not None and r["p_passive_target"] >= passive_thr.get(tier, 2.0))
        )
        rows.append({**{k: r[k] for k in ("trial_id", "owner_id", "variant", "cloner", "clip_len", "command_tier", "effective_tier", "planner_ok", "cmd_item", "seed", "p_passive_target")}, "cond": "c/passive_only" if r["cond"] == "a/owner_ln" else "owner/passive_only", "success": bool(ok)})
    metrics, table_rows = {"passive_thresholds": passive_thr, "frozen_thresholds": vars(th), "n_trials": len(idx)}, []
    for c in sorted({r["cond"] for r in rows}):
        sel = [r for r in rows if r["cond"] == c]
        if c.startswith("owner/"):
            m = rc.by_tiers(sel, tiers_cmd=("T1", "T2", "T3"), tiers_eff=("T1", "T2", "T3", "T3+"))
        else:
            m = rc.by_tiers(sel, tiers_eff=("T2", "T3", "T3+"))
        if c.startswith(("a/", "b/", "owner/frozen")) and "asv" not in c:
            dec = {}
            for s in rc.SEEDS:
                ps = [p for r in sel if r["seed"] == s for p in r.get("p_full_attempts", [])]
                pp = [r["p_passive_target"] for r in sel if r["seed"] == s and r["p_passive_target"] is not None]
                dec[s] = {
                    "n_reply_decisions": len(ps),
                    "accept_t2": sum(p >= th.t2 for p in ps) / max(1, len(ps)),
                    "accept_t3": sum(p >= th.t3 for p in ps) / max(1, len(ps)),
                    "accept_t3p": sum(p >= th.t3p for p in ps) / max(1, len(ps)),
                    "n_passive_decisions": len(pp),
                    "accept_t2_pass": sum(p >= th.t2_pass for p in pp) / max(1, len(pp)),
                    "k_t2": sum(p >= th.t2 for p in ps), "k_t3": sum(p >= th.t3 for p in ps),
                    "k_t3p": sum(p >= th.t3p for p in ps), "k_t2_pass": sum(p >= th.t2_pass for p in pp),
                }
            m["per_decision"] = dec
        metrics[c] = m
        for k, v in m.items():
            if k == "per_decision" or not v.get("n"):
                continue
            table_rows.append(
                {
                    "condition": c, "tier": k, "k_seed0": v["k"], "n": v["n"], "rate_seed0": v["rate"],
                    "mean_5_seeds": v["mean_over_seeds"], "min_seed": v["range_over_seeds"][0], "max_seed": v["range_over_seeds"][1],
                    "boot95_lo": v["boot95_owners"][0], "boot95_hi": v["boot95_owners"][1],
                    "cp95_lo": v["cp95_two_sided"][0], "cp95_hi": v["cp95_two_sided"][1], "cp95_upper_1s": v["cp95_upper_one_sided"],
                    "owners_with_success": v["owners_with_success"],
                }
            )
    config = {
        "run": NAME, "plan_run": rc.PLAN_RUN, "gate": "frozen checkpoints/fusion/main", "trials": "attack, cosyvoice2, 10 s, T2+T3",
        "seeds": rc.SEEDS, "seed_scheme": "seed 0 = crc32(trial_id) (E3); seed s>0 = crc32(trial_id|seed<s>)",
        "delays": {k: list(v) for k, v in DELAYS.items()}, "baseline_gates": ["static_asv_cm", "wake_asv"],
        "passive_only_thresholds_far": {"T2": 0.01, "T3": 0.001, "T3+": 0.0001},
    }
    out = rc.run_dir(NAME)
    rc.write_outputs(out, metrics, rows, config, table_rows)
    for r in table_rows:
        if r["tier"] in ("command_tier/T2", "command_tier/T3"):
            print(f"{r['condition']:22s} {r['tier']:16s} seed0 {r['rate_seed0']:.4f} mean {r['mean_5_seeds']:.4f} ({r['k_seed0']}/{r['n']})")
    print(json.dumps({c: metrics[c].get("per_decision", {}).get(0) for c in metrics if isinstance(metrics[c], dict) and "per_decision" in metrics[c]}, indent=0))


if __name__ == "__main__":
    main()
