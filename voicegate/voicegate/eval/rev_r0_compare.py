"""R0: compare the reproduction runs in results/R0_reproduction/ with the released runs, trial by trial and metric by metric.

Usage: python -m voicegate.eval.rev_r0_compare
"""

import json

from voicegate.config import project_root

REL = {"E3": "E3_20261210-132521", "E4": "E4_20261210-135146"}


def load_rows(path):
    return {(r["gate"], r["trial_id"]): r for r in (json.loads(x) for x in path.open())}


def diff_json(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing on one side")
            else:
                out += diff_json(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out += diff_json(x, y, f"{path}[{i}]")
    elif a != b:
        out.append(f"{path}: {a} != {b}")
    return out


def main() -> None:
    root = project_root()
    r0 = root / "results/R0_reproduction"
    report = {}
    for exp, rel in REL.items():
        new = max(p for p in r0.glob(f"{exp}_*") if p.is_dir())
        a, b = load_rows(new / "trials.jsonl"), load_rows(root / "results" / rel / "trials.jsonl")
        keys = set(a) | set(b)
        fields = ("success", "blocked_target", "challenges", "added_s", "second", "decisions")
        dif = [k for k in keys if k not in a or k not in b or any(a[k][f] != b[k][f] for f in fields)]
        vg = [k for k in keys if k[0] == "voicegate"]
        vg_dif = [k for k in dif if k[0] == "voicegate"]
        m_new = json.loads((new / "metrics.json").read_text())
        m_rel = json.loads((root / "results" / rel / "metrics.json").read_text())
        mdiff = diff_json(m_new, m_rel)
        report[exp] = {
            "new_run": new.name,
            "released_run": rel,
            "rows_new": len(a),
            "rows_released": len(b),
            "rows_differing_all_gates": len(dif),
            "voicegate_rows": len(vg),
            "voicegate_rows_differing": len(vg_dif),
            "metrics_json_differences": mdiff[:50],
            "n_metrics_json_differences": len(mdiff),
        }
    ts_new = json.loads((r0 / "timing_stress/metrics.json").read_text())
    ts_rel = json.loads((root / "results/timing_stress/metrics.json").read_text())
    tdiff = diff_json(ts_new, ts_rel)
    report["timing_stress"] = {"n_differences": len(tdiff), "differences": tdiff[:50], "validation": ts_new["validation"]}
    vg = json.loads((r0 / report["E3"]["new_run"] / "metrics.json").read_text())["voicegate"]
    ts = {(r["part"], r["gate"], tuple(r["mode"])): r for r in ts_new["rows"]}
    b0 = ts[("B", "frozen", ("fix", 0.0))]
    report["expected_values_check"] = {
        "voicegate_T2_attack": [vg["attack_success"]["T2"]["rate"], 91 / 5600],
        "voicegate_T3_attack": [vg["attack_success"]["T3"]["rate"], 1 / 5600],
        "voicegate_owner_all": [vg["owner_success"]["all"]["rate"], 0.885],
        "voicegate_owner_T2": [vg["owner_success"]["T2"]["rate"], 0.931],
        "voicegate_owner_T3": [vg["owner_success"]["T3"]["rate"], 0.723],
        "challenges_per_task": [vg["friction"]["all"]["challenges_per_task"], 0.94],
        "delay0_T3_all_cloners": [b0["T3"]["rate"], 0.229],
        "delay0_T3_by_cloner": [b0["T3_by_cloner"], {"f5": 0.081, "xtts": 0.033, "cosyvoice2": 0.523}],
        "ad0_T2": [ts_new["validation"]["ad0_T2"], 0.521],
        "ad0_T3": [ts_new["validation"]["ad0_T3"], 0.200],
    }
    (r0 / "metrics.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
