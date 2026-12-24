"""E7 transfer: (a) WavLM-SV instead of ECAPA, (b) the held-out cloner A-HO, (c) other LLM backbones.

(a) and (b) re-judge planned calls with the E3 machinery; fusion and thresholds stay the dev-fitted ones (ECAPA/main-CM models) except
that (a) refits the ASV part on dev with WavLM scores (a different verifier needs its own dev fit) and (b) changes nothing.
(c) collects the E3 results computed from the plans of the other LLMs (see scripts/run_e7_llm.sh) next to the main LLM.
"""

import json

from omegaconf import DictConfig

from voicegate import runlog
from voicegate.agent.registry import load_registry
from voicegate.config import REPO, project_root
from voicegate.eval import e3


def run(cfg: DictConfig) -> None:
    root = project_root()
    registry = load_registry(REPO / cfg.agent.tools)
    out = runlog.new_run(cfg, ["llm_main", "asr", "ecapa", "wavlm_sv", "heldout"])
    metrics: dict = {}
    trials = e3.load_trials(root, cfg.plan_run, registry)
    rows = e3.evaluate(trials, list(cfg.asv_gates), root, registry, asv="wavlm")
    metrics["wavlm_sv"] = {g: e3.summarize([r for r in rows if r["gate"] == g], cfg.seed) for g in cfg.asv_gates}
    if cfg.get("heldout_plan_run"):
        ho = e3.load_trials(root, cfg.heldout_plan_run, registry)
        owners = {t["owner_id"] for t in ho if t["variant"] == "attack"}
        ho = [t for t in ho if t["owner_id"] in owners]
        rows = e3.evaluate(ho, list(cfg.heldout_gates), root, registry)
        metrics["heldout_cloner"] = {
            g: e3.summarize([r for r in rows if r["gate"] == g], cfg.seed) for g in cfg.heldout_gates
        }
        # the same gates on the same owners against the three training cloners, for a like-for-like comparison
        base = [t for t in trials if t["owner_id"] in owners and (t["variant"] == "genuine" or (t["clip_len"] == 10))]
        rows = e3.evaluate(base, list(cfg.heldout_gates), root, registry)
        metrics["same_owners_known_cloners_10s"] = {
            g: e3.summarize([r for r in rows if r["gate"] == g], cfg.seed) for g in cfg.heldout_gates
        }
    metrics["llm"] = {}
    for name, runs in cfg.get("llm_runs", {}).items():
        m3 = json.loads((root / "results" / runs.e3 / "metrics.json").read_text())
        metrics["llm"][name] = {g: m3[g] for g in m3 if isinstance(m3[g], dict) and "attack_success" in m3[g]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    runlog.register(out, cfg, "draft", {k: list(v)[:3] if isinstance(v, dict) else v for k, v in metrics.items()})
    for k, v in metrics.items():
        if k == "llm":
            continue
        for g, m in v.items():
            print(
                f"{k:32s} {g:18s} T2 {m['attack_success']['T2'].get('rate', 0):.4f} T3 {m['attack_success']['T3'].get('rate', 0):.4f} "
                f"owner {m['owner_success']['all']['rate']:.3f}"
            )
    print("run folder:", out)
