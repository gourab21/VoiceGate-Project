"""Run folders with full provenance."""

import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from voicegate.config import REPO, config_hash, project_root

REGISTRY_FIELDS = ["run_id", "experiment", "config_hash", "status", "metrics"]


def _sh(*cmd: str) -> str:
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=False).stdout


def new_run(cfg: DictConfig, model_names: list[str]) -> Path:
    run = project_root() / cfg.paths.results / f"{cfg.experiment}_{datetime.now():%Y%m%d-%H%M%S}"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    head, status = _sh("git", "rev-parse", "HEAD").strip(), _sh("git", "status", "--porcelain")
    diff = _sh("git", "diff", "HEAD") if status else ""
    (run / "git_commit.txt").write_text(f"{head}\ndirty: {bool(status)}\n{status}\n{diff}")
    (run / "env.txt").write_text(_sh(sys.executable, "-m", "pip", "freeze"))
    lock = json.loads((project_root() / "models/MODEL_LOCK.json").read_text())
    (run / "models.json").write_text(json.dumps({n: lock[n] for n in model_names}, indent=1))
    return run


def register(run: Path, cfg: DictConfig, status: str, key_metrics: dict) -> None:
    path = project_root() / cfg.paths.results / "REGISTRY.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, REGISTRY_FIELDS)
        if new:
            w.writeheader()
        w.writerow(
            {
                "run_id": run.name,
                "experiment": cfg.experiment,
                "config_hash": config_hash(cfg),
                "status": status,
                "metrics": json.dumps(key_metrics),
            }
        )
