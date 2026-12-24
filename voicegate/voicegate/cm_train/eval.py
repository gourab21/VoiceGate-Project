"""E1: score a CM model on a labelled set and report EER / minDCF (overall, per attack, per codec).

Usage: python -m voicegate.cm_train.eval --name XLSR-AASIST-ft_s0 --model xlsr_aasist --weights <best.pt> \
           --sets asvspoof5:dev asvspoof5:eval
Writes results/cm/<name>/ {scores_<set>.tsv, metrics_<set>.json}. Finished sets are skipped.
"""

import argparse
import json

import numpy as np
import pandas as pd

from voicegate.cm_train.data import load_manifest
from voicegate.cm_train.metrics import cm_metrics
from voicegate.cm_train.models import build
from voicegate.cm_train.score import score_files
from voicegate.config import project_root


def breakdown(df: pd.DataFrame, column: str) -> dict:
    """EER per value of `column`. Attacks are scored against all bona fide; codecs within their own trials."""
    out = {}
    if column not in df:
        return out
    bona = df.label == "bonafide"
    for value in sorted(df[column].fillna("-").unique()):
        pick = df[column].fillna("-") == value
        if column == "attack_type":
            pick = pick & ~bona | bona
            if value == "-":
                continue
        sub = df[pick]
        if sub.label.nunique() == 2:
            out[str(value)] = cm_metrics(sub.score, sub.label == "bonafide")["eer"]
    return out


def evaluate(name: str, model_kind: str, weights: str, sets: list[str], batch: int = 64, limit: int = 0, model=None):
    """Score one model on each set (skipping finished ones). Returns (metrics per set tag, model for reuse)."""
    root = project_root()
    out = root / "results/cm" / name
    out.mkdir(parents=True, exist_ok=True)
    done = {}
    for spec in sets:
        manifest, split = spec.split(":")
        tag = f"{manifest}_{split}" + (f"_first{limit}" if limit else "")
        if (out / f"metrics_{tag}.json").exists():
            print(f"[skip] {name} {tag}")
            done[tag] = json.loads((out / f"metrics_{tag}.json").read_text())
            continue
        df = load_manifest(manifest, split)
        if limit:
            df = df.sample(limit, random_state=0)
        model = model or build(model_kind, weights).to("cuda").eval()
        df["score"] = score_files(model, [str(root / p) for p in df.path], batch=batch, progress=True)
        keep = [c for c in ("utt_id", "speaker_id", "label", "attack_type", "codec", "score") if c in df]
        df[keep].to_csv(out / f"scores_{tag}.tsv", sep="\t", index=False, float_format="%.6f")
        metrics = {
            **cm_metrics(df.score, df.label == "bonafide"),
            "weights": weights,
            "eer_per_attack": breakdown(df, "attack_type"),
            "eer_per_codec": breakdown(df, "codec"),
        }
        assert np.isfinite(metrics["eer"])
        (out / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=1))
        print(f"{name} {tag}: EER {metrics['eer']:.2f}%  minDCF {metrics['min_dcf']:.4f}", flush=True)
        done[tag] = metrics
    return done, model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--sets", nargs="+", default=["asvspoof5:dev", "asvspoof5:eval"])
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    evaluate(args.name, args.model, args.weights, args.sets, args.batch, args.limit)


if __name__ == "__main__":
    main()
