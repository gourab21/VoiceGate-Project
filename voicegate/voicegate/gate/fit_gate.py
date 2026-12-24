"""Fit the gate's fusion models and per-tier thresholds on DEV owners only, then freeze them.

Usage: python -m voicegate.gate.fit_gate [--out checkpoints/fusion/main]
Dataset (corpus protocol, voicegate/gate/corpus.py): per dev owner, genuine trials = held-out command audio + the owner's
own recording of a challenge phrase (latency sampled); attack trials = clone command + clone reply of the same
cloner and reference length (latency = ASR + synthesis); replay trials = replayed command + replayed reply.
"""

import argparse
import json

import numpy as np

from voicegate.config import project_root
from voicegate.gate.content import content_score
from voicegate.gate.corpus import ASR_OVERHEAD_S, REPLAY_LATENCY_S, ScoreTable
from voicegate.gate.fusion import FULL, PASSIVE, Fusion, design, ece, threshold_for_far
from voicegate.gate.latency import attacker_latency, genuine_latency

FARS = {"t2_pass": 0.01, "t2": 0.01, "t3": 0.001, "t3p": 0.0001}


def build_rows(t: ScoreTable, split: str, seed: int = 0, per_owner_genuine: int = 60):
    """Returns dict of arrays plus labels y (1 = genuine) and group names."""
    rng = np.random.default_rng(seed)
    d = t.df[t.df.split == split]
    cols = {k: [] for k in ["asv_cmd", "cm_cmd", "asv_resp", "cm_resp", "content", "lat"]}
    y, group = [], []

    def add(cmd, rep, text, lat, label, g):
        cols["asv_cmd"].append(cmd.asv_snorm)
        cols["cm_cmd"].append(cmd.cm)
        cols["asv_resp"].append(rep.asv_snorm)
        cols["cm_resp"].append(rep.cm)
        cols["content"].append(content_score(text, str(rep.hyp)))
        cols["lat"].append(lat)
        y.append(label)
        group.append(g)

    for owner, od in d.groupby("owner_id"):
        gaud = od[od.role == "genuine_audio"]
        grep = od[od.role == "genuine_reply"]
        for _ in range(per_owner_genuine):
            cmd = gaud.iloc[int(rng.integers(len(gaud)))]
            rep = grep.iloc[int(rng.integers(len(grep)))]
            add(cmd, rep, rep.text, genuine_latency(rng), 1, "genuine")
        for (cloner, clip_len), cd in od[od.role == "clone_cmd"].groupby(["cloner", "clip_len"]):
            cr = od[(od.role == "clone_reply") & (od.cloner == cloner) & (od.clip_len == clip_len)]
            for k in range(len(cd)):
                cmd = cd.iloc[k]
                rep = cr.iloc[int(rng.integers(len(cr)))]
                synth = t.synth_s.get(f"clone:{cloner}:{rep.item_id}__{clip_len}", 2.0)
                add(cmd, rep, rep.text, attacker_latency(synth, ASR_OVERHEAD_S), 0, f"{cloner}_{clip_len}")
        rp = od[od.role == "replay"]
        for k in range(len(rp)):
            add(rp.iloc[k], rp.iloc[int(rng.integers(len(rp)))], grep.iloc[0].text, REPLAY_LATENCY_S, 0, "replay")
    return {k: np.array(v) for k, v in cols.items()}, np.array(y), np.array(group)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="checkpoints/fusion/main")
    ap.add_argument("--C", type=float, default=1.0)
    a = ap.parse_args()
    root = project_root()
    out = root / a.out
    out.mkdir(parents=True, exist_ok=True)
    t = ScoreTable(root)
    rows, y, group = build_rows(t, "dev")
    ng = len(np.unique(group[y == 0]))
    w = np.where(y == 1, 0.5 / (y == 1).sum(), 0.0)  # genuine and attacks get equal total weight
    for g in np.unique(group[y == 0]):  # attack groups share the attack half equally
        w[group == g] = 0.5 / ng / (group == g).sum()
    w = w * len(y)  # mean weight 1, so C keeps its usual meaning
    report = {"n": len(y), "genuine": int(y.sum()), "groups": {g: int((group == g).sum()) for g in np.unique(group)}}
    thr = {}
    for name, names in (("passive", PASSIVE), ("full", FULL)):
        X = design(rows, names)
        f = Fusion(names, a.C).fit(X, y, w)
        f.save(out / f"{name}.json")
        p = f.proba(X)
        report[name] = {
            "coef": dict(zip(names, f.coef.round(3).tolist(), strict=True)),
            "ece": ece(p, y),
            "attack_p_max": float(p[y == 0].max()),
        }
        keys = ("t2_pass",) if name == "passive" else ("t2", "t3", "t3p")
        for k in keys:
            th, ach, res = threshold_for_far(p[y == 0], FARS[k])
            thr[k] = {
                "value": th,
                "target_far": FARS[k],
                "dev_far": ach,
                "resolved": res,
                "dev_genuine_accept": float((p[y == 1] >= th).mean()),
            }
    (out / "thresholds.json").write_text(json.dumps(thr, indent=1))
    (out / "fit_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"report": report, "thresholds": thr}, indent=1))


if __name__ == "__main__":
    main()
