"""R4 second device: how the conclusions depend on the assumed confirmation rates. Closed form, as part D of
eval/timing_stress.py:
  fallback: owner o3 + (no3 - o3) po      attacker a3 + (na - a3) pa    (confirmation after a failed challenge)
  instead:  owner no3 po                  attacker na pa                (confirmation in place of the challenge)
  both:     owner o3 po                   attacker a3 pa                (challenge and confirmation)
o3, a3: T3 success with the gate; no3, na: T3 success without a gate (planner produced the call). po, pa: confirmation rates
(ASSUMED values). Owner overall success: the other tiers unchanged.
Inputs (all from earlier runs): E3 voicegate (results/R0_reproduction/E3_*), AD-0 (timing_stress), CosyVoice2 at 0 s (R3).
Usage: python -m voicegate.eval.rev_r4_second_device
"""

import json

import numpy as np

from voicegate.eval import rev_common as rc

NAME = "R4_second_device"
PO = [0.70, 0.80, 0.90, 0.95, 0.98, 1.00]
PA = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50]
KS = [1, 2, 3, 5]
TARGETS = [0.001, 0.01, 0.05]


def policy(name, o3, no3, a3, na, po, pa):
    if name == "fallback":
        return o3 + (no3 - o3) * po, a3 + (na - a3) * pa
    if name == "instead":
        return no3 * po, na * pa
    return o3 * po, a3 * pa


def main() -> None:
    root = rc.project_root()
    base = rc.load_base(root)
    trials = base["trials"]
    e3dir = max((root / "results/R0_reproduction").glob("E3_*"))
    e3m = json.loads((e3dir / "metrics.json").read_text())["voicegate"]
    ts = json.loads((root / "results/R0_reproduction/timing_stress/metrics.json").read_text())
    r3 = json.loads((root / "results/R3_strong_attacker/metrics.json").read_text())
    gen = [t for t in trials if t["variant"] == "genuine"]
    n_t3, n_all = sum(t["tier"] == "T3" for t in gen), len(gen)
    o3, o_all = e3m["owner_success"]["T3"]["rate"], e3m["owner_success"]["all"]["rate"]
    no3 = float(np.mean([t["none_success"] for t in gen if t["tier"] == "T3"]))
    rest = o_all - o3 * n_t3 / n_all
    cosy0 = next(r for r in r3["command_tier"] if r["cond"] == "a/frozen/0.0" and r["cloner"] == "cosyvoice2" and r["clip_len"] == "all" and r["command_tier"] == "T3")
    att = lambda f: float(np.mean([t["none_success"] for t in trials if t["variant"] == "attack" and t["tier"] == "T3" and f(t)]))
    attackers = {
        "E3_clones": {"a3": e3m["attack_success"]["T3"]["rate"], "na": att(lambda t: True),
                      "source": f"{e3dir.relative_to(root)}/metrics.json voicegate.attack_success.T3"},
        "AD0_cosyvoice2_10s": {"a3": ts["validation"]["ad0_T3"], "na": ts["none_success"]["attack_cosy10_T3"],
                               "source": "results/R0_reproduction/timing_stress/metrics.json validation.ad0_T3"},
        "cosyvoice2_0s_all_lengths": {"a3": cosy0["rate_seed0"], "na": att(lambda t: t["cloner"] == "cosyvoice2"),
                                      "source": "results/R3_strong_attacker/metrics.json command_tier[a/frozen/0.0, cosyvoice2, all, T3]"},
    }
    owner = {"o3": o3, "no3": no3, "owner_all_gate": o_all, "n_T3": n_t3, "n_all": n_all,
             "source": f"{e3dir.relative_to(root)}/metrics.json voicegate.owner_success; none_success from E2 plan"}
    grid = []
    for an, a in attackers.items():
        for pol in ("fallback", "instead", "both"):
            for po in PO:
                for pa in PA:
                    for k in KS:
                        q = 1 - (1 - pa) ** k
                        own, atk = policy(pol, o3, no3, a["a3"], a["na"], po, q)
                        row = {"attacker": an, "policy": pol, "owner_confirms": po, "attacker_confirms_per_prompt": pa, "prompts_k": k,
                               "attacker_confirms_effective": q, "owner_T3": own, "owner_all": rest + own * n_t3 / n_all, "attack_T3": atk,
                               "k_is_model": k > 1}
                        if pol == "both":
                            row["attack_T3_upper_dependent"] = min(a["a3"], q)
                            row["attack_T3_lower_dependent"] = max(0.0, a["a3"] + q - 1)
                        grid.append(row)
    # validation: the three existing pairs against timing_stress part D (AD-0)
    val = []
    for d in ts["confirmation"]:
        g = next(r for r in grid if r["attacker"] == "AD0_cosyvoice2_10s" and r["policy"] == d["policy"] and r["owner_confirms"] == d["owner_confirms"]
                 and r["attacker_confirms_per_prompt"] == d["attacker_confirms"] and r["prompts_k"] == 1)
        val.append({"policy": d["policy"], "po": d["owner_confirms"], "pa": d["attacker_confirms"],
                    "owner_T3_diff": g["owner_T3"] - d["owner_T3"], "owner_all_diff": g["owner_all"] - d["owner_all"], "ad0_T3_diff": g["attack_T3"] - d["ad0_T3"]})
    max_abs = max(abs(v[k]) for v in val for k in ("owner_T3_diff", "owner_all_diff", "ad0_T3_diff"))
    # d: highest attacker confirmation rate with T3 attack success below each target
    limits = []
    for an, a in attackers.items():
        for pol in ("fallback", "instead", "both"):
            A, B = {"fallback": (a["a3"], a["na"] - a["a3"]), "instead": (0.0, a["na"]), "both": (0.0, a["a3"])}[pol]
            for tgt in TARGETS:
                if A >= tgt:
                    q = None  # gate alone is already at or above the target
                elif B <= 0:
                    q = 1.0
                else:
                    q = min(1.0, (tgt - A) / B)
                limits.append({"attacker": an, "policy": pol, "target_T3": tgt, "max_attacker_confirm_rate": q,
                               "note": "unreachable: gate pass rate alone >= target" if q is None else ("any rate" if q == 1.0 else ""),
                               **{f"per_prompt_rate_k{k}": (None if q is None else 1 - (1 - q) ** (1 / k)) for k in KS},
                               # policy both, worst-case dependence: attack = min(gate pass, q)
                               **({"max_rate_upper_dependent": 1.0 if a["a3"] < tgt else tgt} if pol == "both" else {})})
    metrics = {"owner": owner, "attackers": attackers, "validation_vs_timing_stress": val, "validation_max_abs_diff": max_abs,
               "limits": limits, "grid_size": len(grid)}
    config = {"run": NAME, "owner_confirms": PO, "attacker_confirms": PA, "prompts_k": KS, "targets": TARGETS,
              "policies": ["fallback", "instead", "both"], "all_confirmation_rates": "assumed", "repeated_prompts": "model 1-(1-q)^k",
              "dependence_limits_policy_both": "upper min(gate pass, q), lower max(0, gate pass + q - 1)"}
    out = rc.run_dir(NAME)
    rc.write_outputs(out, metrics, grid, config, [r for r in grid if r["prompts_k"] == 1])
    import pandas as pd

    pd.DataFrame(limits).to_csv(out / "table_limits.csv", index=False)
    pd.DataFrame(grid).to_csv(out / "table_grid_all_k.csv", index=False)
    print("validation max abs diff", max_abs)
    print(json.dumps(attackers, indent=1))
    for r in limits:
        print(r["attacker"], r["policy"], r["target_T3"], r["max_attacker_confirm_rate"])


if __name__ == "__main__":
    main()
