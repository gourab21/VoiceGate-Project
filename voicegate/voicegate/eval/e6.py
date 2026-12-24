"""E6 channel robustness: the same trials judged after noise, reverb, phone (G.711), Opus and MP3, for `voicegate` and `static_asv_cm`,
each with the main CM (codec-augmented training) and the CM trained without codec augmentation.

Fusion and thresholds are fitted on clean dev audio; only the test audio goes through the channel (train/test mismatch). The agent's plan
comes from the clean transcripts of the E2 run (channel effects on the agent's own speech recognition are not modelled; stated in the paper).
Also reports the CM EER on VG-Clone (genuine held-out audio vs cloned commands) per channel.
"""

import json

import numpy as np
from omegaconf import DictConfig

from voicegate import runlog
from voicegate.agent.registry import load_registry
from voicegate.config import REPO, project_root
from voicegate.eval import e3
from voicegate.gate.corpus import ScoreTable


def eer(genuine: np.ndarray, spoof: np.ndarray) -> float:
    scores = np.concatenate([genuine, spoof])
    labels = np.concatenate([np.ones(len(genuine)), np.zeros(len(spoof))])
    order = np.argsort(-scores)
    tp, fp = np.cumsum(labels[order]), np.cumsum(1 - labels[order])
    frr, far = 1 - tp / labels.sum(), fp / (1 - labels).sum()
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2)


def cm_eer(table: ScoreTable) -> dict:
    d = table.df[
        (table.df.split == "test") & table.df.clip_len.isin([0, 10])
    ]  # only the items that went through the channel
    gen = d[d.role == "genuine_audio"].cm.to_numpy()
    out = {"all": eer(gen, d[d.role == "clone_cmd"].cm.to_numpy())}
    for c in sorted(d[d.role == "clone_cmd"].cloner.unique()):
        out[c] = eer(gen, d[(d.role == "clone_cmd") & (d.cloner == c)].cm.to_numpy())
    return out


def run(cfg: DictConfig) -> None:
    root = project_root()
    registry = load_registry(REPO / cfg.agent.tools)
    trials = [
        t for t in e3.load_trials(root, cfg.plan_run, registry) if t["variant"] == "genuine" or t["clip_len"] == 10
    ]
    out = runlog.new_run(cfg, ["llm_main", "asr", "ecapa"])
    metrics: dict = {}
    for ch in [None, *cfg.channels]:
        for cm in cfg.cms:
            name = f"{ch or 'clean'}/{cm}"
            rows = e3.evaluate(trials, list(cfg.gates), root, registry, cm=cm, channel=ch)
            m = {g: e3.summarize([r for r in rows if r["gate"] == g], cfg.seed) for g in cfg.gates}
            m["cm_eer_vgclone"] = cm_eer(ScoreTable(root, cm=cm, channel=ch))
            metrics[name] = m
            line = " | ".join(
                f"{g} T3 {m[g]['attack_success']['T3']['rate']:.4f} owner {m[g]['owner_success']['all']['rate']:.3f}"
                for g in cfg.gates
            )
            print(f"{name:16s} CM EER {m['cm_eer_vgclone']['all']:.3f} | {line}", flush=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    runlog.register(
        out, cfg, "draft", {k: round(v["voicegate"]["attack_success"]["T3"]["rate"], 4) for k, v in metrics.items()}
    )
    print("run folder:", out)
