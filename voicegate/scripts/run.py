#!/usr/bin/env python
"""python scripts/run.py --config configs/exp/E0.yaml [key=value ...]"""

import argparse
import importlib

from voicegate.config import load_config

EXPERIMENTS = {
    "E0": "voicegate.eval.e0",
    "E1": "voicegate.eval.e1",
    "E2": "voicegate.eval.e2",
    "E3": "voicegate.eval.e3",
    "E4": "voicegate.eval.e4",
    "E6": "voicegate.eval.e6",
    "E7": "voicegate.eval.e7",
    "E5": "voicegate.eval.e5",
    "E10": "voicegate.eval.e10",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    importlib.import_module(EXPERIMENTS[cfg.experiment]).run(cfg)


if __name__ == "__main__":
    main()
