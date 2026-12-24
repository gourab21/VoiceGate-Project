"""E1: CM quality. Scores every CM (AASIST-pre, AASIST-ft x seeds, XLSR-AASIST-ft x seeds, no-codec ablation)
on ASVspoof 5 dev and eval. Per-model results are written by voicegate.cm_train.eval to results/cm/<name>/ and are
skipped if present, so the run can be restarted. The run folder holds the aggregate (mean +- std over seeds).
"""

import json
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from voicegate.cm_train.eval import evaluate
from voicegate.config import project_root
from voicegate.runlog import new_run, register


def model_list(cfg: DictConfig, root: Path) -> list[dict]:
    """[{group, name, kind, weights}] for every model that exists on disk."""
    items = [
        {
            "group": "AASIST-pre",
            "name": "AASIST-pre",
            "kind": "aasist",
            "weights": str(root / "models/cm/aasist/AASIST.pth"),
        }
    ]
    for group, kind, prefix in (
        ("AASIST-ft", "aasist", "aasist"),
        ("XLSR-AASIST-ft", "xlsr_aasist", "xlsr_aasist"),
        ("XLSR-AASIST-ft (no codec aug)", "xlsr_aasist", "xlsr_aasist_nocodec"),
    ):
        for seed in cfg.seeds:
            run = f"{prefix}_s{seed}"
            best = root / "checkpoints/cm" / run / "best.pt"
            if (root / "checkpoints/cm" / run / "DONE").exists() and best.exists():
                items.append({"group": group, "name": run, "kind": kind, "weights": str(best)})
    return items


def aggregate(rows: list[dict], tags: list[str]) -> dict:
    """Mean and std (ddof=1 when there are 2+ seeds) of EER and minDCF per group and set."""
    table: dict = {}
    for group in dict.fromkeys(r["group"] for r in rows):
        for tag in tags:
            vals = [r["metrics"][tag] for r in rows if r["group"] == group and tag in r["metrics"]]
            if not vals:
                continue
            entry = {"n": len(vals)}
            for key in ("eer", "min_dcf"):
                x = np.array([v[key] for v in vals], dtype=float)
                entry[key] = {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else None}
            table.setdefault(group, {})[tag] = entry
    return table


def markdown(table: dict, tags: list[str]) -> str:
    def cell(e: dict, key: str, scale: float = 1.0, nd: int = 2) -> str:
        m, s = e[key]["mean"] * scale, e[key]["std"]
        return f"{m:.{nd}f}" + (f" ± {s * scale:.{nd}f}" if s is not None else "")

    head = "| Model | n | " + " | ".join(f"{t} EER % | {t} minDCF" for t in tags) + " |"
    lines = [head, "|" + "---|" * (2 + 2 * len(tags))]
    for group, per in table.items():
        n = max(e["n"] for e in per.values())
        cells = [(cell(per[t], "eer"), cell(per[t], "min_dcf", nd=3)) if t in per else ("-", "-") for t in tags]
        lines.append(f"| {group} | {n} | " + " | ".join(f"{a} | {b}" for a, b in cells) + " |")
    return "\n".join(lines)


def run(cfg: DictConfig) -> None:
    root = project_root()
    run_dir = new_run(cfg, ["aasist", "xlsr"])
    rows = []
    tags = [s.replace(":", "_") for s in cfg.sets]
    for item in model_list(cfg, root):
        metrics, _ = evaluate(item["name"], item["kind"], item["weights"], list(cfg.sets), cfg.batch, cfg.limit)
        rows.append({**item, "metrics": metrics})
    table = aggregate(rows, tags)
    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "table": table,
                "per_model": [
                    {k: r[k] for k in ("group", "name", "weights")}
                    | {
                        "metrics": {
                            t: {k: m[k] for k in ("eer", "min_dcf", "eer_threshold") if k in m}
                            for t, m in r["metrics"].items()
                        }
                    }
                    for r in rows
                ],
            },
            indent=1,
        )
    )
    (run_dir / "table.md").write_text(markdown(table, tags))
    print(markdown(table, tags))
    register(run_dir, cfg, "final", {g: {t: e["eer"]["mean"] for t, e in per.items()} for g, per in table.items()})
    print(f"run folder: {run_dir}")
