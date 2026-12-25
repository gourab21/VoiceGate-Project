"""R6 confidence bounds for each tier: what do the data support for 1% (T2), 0.1% (T3) and 0.01% (T3+)?

a per-trial attack success with bootstrap (owners) and exact one- and two-sided 95% bounds, by command and effective tier,
  for E3 (voicegate, recomputed with the frozen gate, seed 0, checked against the released trials), AD-0, R1 and R3 at 0 s
b single decisions: frozen fusion scores of the dev rows the thresholds were set on (fit_gate.build_rows, seed 0) and of the
  test rows (seed 1, as gate/baselines.py), cloned and replayed audio, per threshold; clones also with the reply time set to 0 s
c trials needed to show a rate below the target when no attack succeeds
d design effect from the owner-level variance, effective sample size, owner-level bounds
Usage: python -m voicegate.eval.rev_r6_bounds
"""

import gzip
import json
import math

import numpy as np
import pandas as pd

from voicegate.eval import rev_common as rc
from voicegate.gate.corpus import Scenario
from voicegate.gate.fit_gate import FARS, build_rows
from voicegate.gate.fusion import FULL, PASSIVE, design

NAME = "R6_bounds"
TARGETS = {"T2": 0.01, "T3": 0.001, "T3+": 0.0001}


def design_effect(rows) -> dict:
    """Ratio-estimator cluster variance over owners vs binomial variance."""
    df = pd.DataFrame(rows)
    n, k = len(df), int(df.success.sum())
    if k == 0 or k == n:
        return {"n": n, "k": k, "deff": None, "n_eff": None, "note": "no variance (k = 0 or k = n)"}
    p = k / n
    g = df.groupby("owner_id").success.agg(["sum", "count"])
    m = len(g)
    var_cl = m / (m - 1) * float(((g["sum"] - p * g["count"]) ** 2).sum()) / n**2
    var_bin = p * (1 - p) / n
    deff = var_cl / var_bin
    nbar = n / m
    return {"n": n, "k": k, "owners": m, "deff": deff, "n_eff": n / deff, "icc_est": (deff - 1) / (nbar - 1) if nbar > 1 else None,
            "enough_successes": k >= 10}


def tier_table(rows, label) -> list[dict]:
    out = []
    for field in ("command_tier", "effective_tier"):
        for tier in ("all", "T2", "T3", "T3+"):
            sel = [r for r in rows if tier == "all" or r[field] == tier]
            if not sel:
                continue
            m = rc.rate(sel)
            out.append({"source": label, "tier_type": field, "tier": tier, **{k: m[k] for k in ("k", "n", "owners", "owners_with_success", "rate")},
                        "boot95_lo": m["boot95_owners"][0], "boot95_hi": m["boot95_owners"][1], "cp95_lo": m["cp95_two_sided"][0],
                        "cp95_hi": m["cp95_two_sided"][1], "cp95_upper_1s": m["cp95_upper_one_sided"],
                        "target": TARGETS.get(tier), "upper_below_target": (m["cp95_upper_one_sided"] < TARGETS[tier]) if tier in TARGETS else None,
                        "owner_level_cp95_upper_1s": rc.cp_bounds(m["owners_with_success"], m["owners"])["cp95_upper_one_sided"],
                        **{f"deff_{k}": v for k, v in design_effect(sel).items() if k in ("deff", "n_eff", "icc_est")}})
    return out


def read_rows(path, cond, seed=0):
    with gzip.open(path, "rt") as f:
        return [r for r in map(json.loads, f) if r["cond"] == cond and r["seed"] == seed]


def main() -> None:
    root = rc.project_root()
    base = rc.load_base(root)
    table, bank = base["table"], base["bank"]
    att = [i for i, t in enumerate(base["trials"]) if t["variant"] == "attack" and t["tier"] in ("T2", "T3")]
    cosy10 = [i for i in att if base["trials"][i]["cloner"] == "cosyvoice2" and base["trials"][i]["clip_len"] == 10]

    def mk(reply, delay):
        def make(t, s):
            sc = t["scenario"]
            o = rc.FlexObserver(table, Scenario(sc.kind, sc.cloner, sc.clip_len, s), reply=reply, delay=delay, bank=bank)
            return rc.build_gate(base, base["frozen"], o, s), o

        return make

    conds = {"E3": mk("clone", ("e3",)), "AD0": mk("clone", rc.OWNER_LN)}
    jobs = [("E3", i, 0) for i in att] + [("AD0", i, 0) for i in cosy10]
    rows = rc.run_jobs(base, conds, jobs, keep_replies=False)
    e3 = [r for r in rows if r["cond"] == "E3"]
    ad0 = [r for r in rows if r["cond"] == "AD0"]
    with open(root / "results/E3_20261210-132521/trials.jsonl") as f:
        ref = {r["trial_id"]: r["success"] for r in map(json.loads, f) if r["gate"] == "voicegate"}
    e3_check = sum(ref[r["trial_id"]] != r["success"] for r in e3)
    ts = json.loads((root / "results/timing_stress/metrics.json").read_text())["validation"]
    ad0_check = {t: rc.rate([r for r in ad0 if r["command_tier"] == t])["rate"] for t in ("T2", "T3")}
    sources = {"E3_voicegate": e3, "AD0_cosyvoice2_10s": ad0,
               "R1_a_replay_0.5s": read_rows(root / "results/R1_replay/trials.jsonl.gz", "a/0.5s"),
               "R1_a_replay_0s": read_rows(root / "results/R1_replay/trials.jsonl.gz", "a/0s"),
               "R1_b_clone_cmd_replay_reply_0.5s": read_rows(root / "results/R1_replay/trials.jsonl.gz", "b/0.5s"),
               "R3_clone_0s_all": read_rows(root / "results/R3_strong_attacker/trials.jsonl.gz", "a/frozen/0.0"),
               "R3_clone_0s_cosyvoice2": [r for r in read_rows(root / "results/R3_strong_attacker/trials.jsonl.gz", "a/frozen/0.0") if r["cloner"] == "cosyvoice2"]}
    a_rows = [x for lbl, rs in sources.items() for x in tier_table(rs, lbl)]
    # b: single decisions
    fp, ff, th = base["frozen"]
    thr = {"t2_pass": th.t2_pass, "t2": th.t2, "t3": th.t3, "t3p": th.t3p}
    b_rows = []
    for split, seed in (("dev", 0), ("test", 1)):
        rws, y, grp = build_rows(table, split, seed=seed)
        variants = {"as_fitted": rws}
        r0 = dict(rws)
        r0["lat"] = np.where(y == 0, 0.0, rws["lat"])  # impostor replies at 0 s, genuine unchanged
        variants["impostor_reply_0s"] = r0
        for vname, R in variants.items():
            pp, pf = fp.proba(design(R, PASSIVE)), ff.proba(design(R, FULL))
            for kind, mask in (("cloned", (y == 0) & (grp != "replay")), ("replayed", grp == "replay"), ("genuine", y == 1)):
                if vname == "impostor_reply_0s" and kind == "genuine":
                    continue
                for tn, tv in thr.items():
                    s = pp if tn == "t2_pass" else pf
                    k, n = int((s[mask] >= tv).sum()), int(mask.sum())
                    tgt = FARS[tn]
                    b_rows.append({"split": split, "reply_time": vname, "audio": kind, "threshold": tn, "threshold_value": tv, "target_far": tgt,
                                   "k_accepted": k, "n_decisions": n, "rate": k / n, **{kk: v for kk, v in rc.cp_bounds(k, n).items()},
                                   "n_needed_rule_of_three": math.ceil(3 / tgt), "resolvable_n_ge_1_over_target": n >= 1 / tgt})
    b_df = pd.DataFrame(b_rows)
    b_df["cp95_lo"] = b_df.cp95_two_sided.str[0]
    b_df["cp95_hi"] = b_df.cp95_two_sided.str[1]
    b_df = b_df.drop(columns="cp95_two_sided")
    # c: trials needed with zero successes
    c_rows = [{"tier": t, "target": p, "rule_of_three": math.ceil(3 / p), "exact_n_upper_1s_below_target": math.ceil(math.log(0.05) / math.log(1 - p))}
              for t, p in TARGETS.items()]
    # d: owner-level statement
    d_owner = {"0_of_70_owners_upper_1s": rc.cp_bounds(0, 70)["cp95_upper_one_sided"], "formula": "1 - 0.05^(1/70)", "value_formula": 1 - 0.05 ** (1 / 70)}
    t3p_e3 = [r for r in e3 if r["effective_tier"] == "T3+"]
    e_info = {"E3_T3plus_trials": len(t3p_e3), "E3_T3plus_successes": int(sum(r["success"] for r in t3p_e3)),
              "E3_T3plus_owners": len({r["owner_id"] for r in t3p_e3}),
              "cp95_upper_1s": rc.cp_bounds(int(sum(r["success"] for r in t3p_e3)), len(t3p_e3))["cp95_upper_one_sided"],
              "needed_for_0.01pct": c_rows[2]["exact_n_upper_1s_below_target"],
              "dev_rows_for_t3p": b_df[(b_df.split == "dev") & (b_df.reply_time == "as_fitted") & (b_df.audio != "genuine") & (b_df.threshold == "t3p")].n_decisions.sum()}
    metrics = {"checks": {"E3_recomputed_vs_released_differences": e3_check, "AD0_recomputed": ad0_check, "AD0_released": {"T2": ts["ad0_T2"], "T3": ts["ad0_T3"]}},
               "a_trials": a_rows, "b_decisions": b_df.to_dict("records"), "c_trials_needed": c_rows, "d_owner_level": d_owner, "e_T3plus": e_info}
    config = {"run": NAME, "targets": TARGETS, "bootstrap": "eval.metrics.rate_ci over owners, 1,000 resamples, seed 0",
              "exact": "Clopper-Pearson (scipy beta)", "seed": 0, "decision_rows": "fit_gate.build_rows dev seed 0 / test seed 1",
              "sources": {"R1": "results/R1_replay/trials.jsonl.gz seed 0", "R3": "results/R3_strong_attacker/trials.jsonl.gz seed 0"}}
    out = rc.run_dir(NAME)
    rc.write_outputs(out, metrics, None, config, a_rows)
    b_df.to_csv(out / "table_decisions.csv", index=False)
    pd.DataFrame(c_rows).to_csv(out / "table_trials_needed.csv", index=False)
    print(json.dumps(metrics["checks"]), json.dumps(e_info, default=int), json.dumps(d_owner))
    for r in a_rows:
        print(f"{r['source']:34s} {r['tier_type']:15s} {r['tier']:4s} {r['k']}/{r['n']} rate {r['rate']:.5f} cp1s {r['cp95_upper_1s']:.5f} owners {r['owners_with_success']}/{r['owners']} deff {r['deff_deff']}")
    print(b_df[b_df.reply_time == "as_fitted"][["split", "audio", "threshold", "k_accepted", "n_decisions", "rate", "cp95_upper_one_sided"]].to_string())


if __name__ == "__main__":
    main()
