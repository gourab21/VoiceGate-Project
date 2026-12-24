"""Configuration loading. All data paths are resolved against $PROJECT_ROOT, code paths against the repo."""

import hashlib
import json
import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

REPO = Path(__file__).resolve().parents[1]


def project_root() -> Path:
    return Path(os.environ["PROJECT_ROOT"])


def load_config(path: "str | Path | None" = None, overrides: "list[str] | None" = None) -> DictConfig:
    """base.yaml, then the experiment file, then key=value overrides."""
    cfg = OmegaConf.load(REPO / "configs/base.yaml")
    if path:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(path))
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides or [])))


def config_hash(cfg: DictConfig) -> str:
    blob = json.dumps(OmegaConf.to_container(cfg, resolve=True), sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]
