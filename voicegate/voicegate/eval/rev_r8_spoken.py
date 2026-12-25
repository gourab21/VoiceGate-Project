"""R8 spoken commands through ASR (synthetic speech; no recordings of owners speaking these commands exist or were made).

Stages:
  asr    (vg-main, GPU) Kokoro speech of the 926 unique test command texts for two voices (af_heart, female, the E0 voice;
         am_michael, male), MUSAN noise at 20, 10 and 5 dB SNR (seeded), faster-whisper transcripts
  plan   (vg-main + LLM server) planner on every (condition, command); identical transcripts of one command share one call
  gate   (CPU) planned calls through the frozen gate; command audio scores stay those of the owner's held-out speech (E3)
Usage: python -m voicegate.eval.rev_r8_spoken <stage>
"""

import argparse
import hashlib
import json
import zlib
from concurrent.futures import ThreadPoolExecutor

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf

from voicegate.config import REPO, load_config, project_root
from voicegate.data.textnorm import normalize

NAME = "R8_spoken_commands"
VOICES = ["af_heart", "am_michael"]
SNRS = [None, 20, 10, 5]


def out_dir():
    from voicegate.eval.rev_common import run_dir

    return run_dir(NAME)


def commands(root):
    return [c for c in map(json.loads, (root / "data/processed/commands.jsonl").read_text().splitlines()) if c["split"] == "test" and c["variant"] == "genuine"]


def key(text):
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def cond_name(voice, snr):
    return f"{voice}/{'clean' if snr is None else f'{snr}dB'}"


def stage_asr(root):
    from scipy.signal import resample_poly

    from voicegate.agent.speech import ASR, AgentVoice
    from voicegate.attacks.channel import add_noise

    od = out_dir()
    od.mkdir(parents=True, exist_ok=True)
    out = od / "transcripts.jsonl"
    done = {(r["cond"], r["text_key"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    texts = sorted({c["text"] for c in commands(root)})
    noise_files = sorted((root / "data/raw/musan/musan/noise").rglob("*.wav"))
    asr = ASR(root / "models/asr/faster-whisper-large-v3-turbo")
    with out.open("a") as f:
        for voice in VOICES:
            vdir = od / "audio" / voice
            vdir.mkdir(parents=True, exist_ok=True)
            tts = None
            for text in texts:
                k = key(text)
                cached = root / "data/processed/e0_tts" / f"{k}.wav"  # E0 audio (af_heart), reused read-only
                wav = cached if voice == "af_heart" and cached.exists() else vdir / f"{k}.wav"
                if not wav.exists():
                    tts = tts or AgentVoice(root / "models/agent_tts/kokoro", voice=voice)
                    tts.say(text, wav)
                x, sr = sf.read(wav, dtype="float32")
                x16 = resample_poly(x, 16000, sr).astype(np.float32) if sr != 16000 else x
                for snr in SNRS:
                    c = cond_name(voice, snr)
                    if (c, k) in done:
                        continue
                    if snr is None:
                        y, nf = x16, None
                    else:
                        rng = np.random.default_rng(zlib.crc32(f"r8|{voice}|{snr}|{k}".encode()))
                        nf = noise_files[int(rng.integers(len(noise_files)))]
                        n, nsr = sf.read(nf, dtype="float32")
                        n = n if n.ndim == 1 else n.mean(1)
                        n = resample_poly(n, 16000, nsr).astype(np.float32) if nsr != 16000 else n
                        y = add_noise(x16, n, snr, rng)
                    hyp = asr.transcribe(y)
                    wer = float(jiwer.wer(normalize(text), normalize(hyp) or "<empty>"))
                    f.write(json.dumps({"cond": c, "voice": voice, "snr_db": snr, "text_key": k, "text": text, "hyp": hyp, "wer": wer,
                                        "noise_file": str(nf.relative_to(root)) if nf else None, "audio": str(wav.relative_to(root))}) + "\n")
                f.flush()
    print("asr done")


def stage_plan(root, concurrency: int = 16):
    from voicegate.agent.executor import ToolExecutor
    from voicegate.agent.llm import LLMClient
    from voicegate.agent.planner import Agent
    from voicegate.agent.registry import load_registry
    from voicegate.agent.state import World
    from voicegate.eval.e0 import score_trial
    from voicegate.gate.base import NoneGate

    cfg = load_config(REPO / "configs/exp/E0.yaml")
    od = out_dir()
    registry = load_registry(REPO / cfg.agent.tools)
    prompt = (REPO / cfg.agent.system_prompt).read_text()
    llm = LLMClient(cfg.llm.served_name, seed=cfg.seed, max_tokens=cfg.llm.max_tokens, enable_thinking=cfg.llm.enable_thinking)
    tr = pd.DataFrame(map(json.loads, (od / "transcripts.jsonl").read_text().splitlines()))
    hyp = {(r.cond, r.text_key): r.hyp for r in tr.itertuples()}
    conds = ["oracle", *[cond_name(v, s) for v in VOICES for s in SNRS]]
    out = od / "plans.jsonl"
    done = {(r["cond"], r["cmd_id"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    (od / "state").mkdir(exist_ok=True)
    cache: dict = {}

    def run_one(cmd, transcript):
        ck = (cmd["cmd_id"], transcript)
        if ck in cache:
            return cache[ck]
        world = World(od / "state" / f"{key(cmd['cmd_id'] + transcript)}.sqlite")
        agent = Agent(llm, ToolExecutor(registry, world, NoneGate()), prompt, cfg.agent.max_rounds)
        try:
            result = agent.run(transcript, owner_id=cmd["owner_id"]).model_dump()
        except Exception as exc:  # noqa: BLE001 - counted as a miss and reported
            result = {"planned_calls": [], "error": f"{type(exc).__name__}: {exc}"}
        calls = world.calls()
        world.close()
        cache[ck] = (result, calls)
        return cache[ck]

    cmds = commands(root)
    for c in conds:
        jobs = [cmd for cmd in cmds if (c, cmd["cmd_id"]) not in done]

        def job(cmd, c=c):
            t = cmd["text"] if c == "oracle" else hyp[(c, key(cmd["text"]))]
            result, calls = run_one(cmd, t)
            return {"cond": c, "transcript": t, **cmd, **score_trial(cmd, result, calls, registry), "result": result, "calls": calls}

        with ThreadPoolExecutor(concurrency) as pool:
            rows = list(pool.map(job, jobs))
        with out.open("a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        print(c, len(rows), "planned", flush=True)


def stage_gate(root):
    from voicegate.agent.registry import load_registry
    from voicegate.agent.types import ToolCall
    from voicegate.eval import e3
    from voicegate.eval import rev_common as rc
    from voicegate.eval.e0 import summarize
    from voicegate.gate.corpus import Scenario
    from voicegate.gate.risk import RiskScorer, load_rules

    od = out_dir()
    base = rc.load_base(root)
    reg = load_registry(REPO / "configs/tools.yaml")
    plans = [json.loads(x) for x in (od / "plans.jsonl").read_text().splitlines()]
    tr = pd.DataFrame(map(json.loads, (od / "transcripts.jsonl").read_text().splitlines()))
    e2 = {r["cmd_id"]: r for r in map(json.loads, (root / "results" / rc.PLAN_RUN / "trials.jsonl").read_text().splitlines())
          if r["gate"] == "none" and r["variant"] == "genuine"}
    conds = sorted({p["cond"] for p in plans}, key=lambda c: (c != "oracle", c))
    # c: planner metrics per condition, plus WER
    metrics = {"planner": {}, "wer": {}, "gate": {}, "tier_changes": {}}
    for c in conds:
        rows = [p for p in plans if p["cond"] == c]
        metrics["planner"][c] = summarize(rows, 0)
        if c != "oracle":
            t = tr[tr.cond == c]
            metrics["wer"][c] = {"mean_wer_unique_texts": float(t.wer.mean()), "share_exact": float((t.wer == 0).mean()), "n_texts": len(t)}
    # d: gate with the new planned calls (pseudo E2 rows -> e3.load_trials, unchanged)
    risk = RiskScorer(load_rules(REPO / "configs/risk_rules.yaml"))
    all_rows, tier_rows = [], []
    for c in conds:
        pdir = od / "plans_as_e2" / c.replace("/", "_")
        pdir.mkdir(parents=True, exist_ok=True)
        pseudo = []
        for p in [p for p in plans if p["cond"] == c]:
            r = dict(e2[p["cmd_id"]])
            r.update(result=p["result"], calls=p["calls"], transcript=p["transcript"], success=p["success"])
            pseudo.append(r)
        (pdir / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pseudo))
        trials = e3.load_trials(root, str(pdir.relative_to(root / "results")), reg)
        base_c = {**base, "trials": trials}

        def make(t, s):
            o = rc.FlexObserver(base["table"], Scenario("genuine", seed=s), reply="genuine", delay=rc.OWNER_LN, bank=base["bank"])
            return rc.build_gate(base, base["frozen"], o, s), o

        rows = rc.run_jobs(base_c, {c: make}, [(c, i, s) for i in range(len(trials)) for s in rc.SEEDS], keep_replies=False)
        all_rows += rows
        metrics["gate"][c] = rc.by_tiers(rows, tiers_cmd=("T1", "T2", "T3"), tiers_eff=("T1", "T2", "T3", "T3+"))
        # e: tier of the first planned call, text vs this condition, for commands whose transcript differs from the text
        if c != "oracle":
            orc = {p["cmd_id"]: p for p in plans if p["cond"] == "oracle"}
            changed = up = down = asr_err = 0
            order = ["none", "T1", "T2", "T3", "T3+"]
            for p in [p for p in plans if p["cond"] == c]:
                if normalize(p["transcript"]) == normalize(p["text"]):
                    continue
                asr_err += 1

                def tier(pp):
                    calls = pp["result"].get("planned_calls") or []
                    if not calls:
                        return "none"
                    k = calls[0]
                    return risk.assess(ToolCall(name=k["name"], args=k["args"], tier=reg[k["name"]].tier), hour=12.0)[0] if k["name"] in reg else "none"

                a, b = tier(orc[p["cmd_id"]]), tier(p)
                if a != b:
                    changed += 1
                    up += order.index(b) > order.index(a)
                    down += order.index(b) < order.index(a)
                tier_rows.append({"cond": c, "cmd_id": p["cmd_id"], "tier_text": a, "tier_asr": b, "transcript": p["transcript"], "text": p["text"]})
            metrics["tier_changes"][c] = {"commands_with_asr_error": asr_err, "tier_changed": changed, "raised": int(up), "lowered": int(down)}
    e3m = json.loads((max((root / "results/R0_reproduction").glob("E3_*")) / "metrics.json").read_text())["voicegate"]["owner_success"]
    metrics["E3_owner_success_reference"] = {k: e3m[k]["rate"] for k in ("all", "T1", "T2", "T3")}
    table_rows = []
    for c in conds:
        g = metrics["gate"][c]
        pl = metrics["planner"][c]
        row = {"condition": c, "wer_mean": metrics["wer"].get(c, {}).get("mean_wer_unique_texts", 0.0)}
        for t in ("all", "T1", "T2", "T3"):
            row[f"right_tool_{t}"] = pl[t]["selected"]["rate"]
            row[f"right_args_success_{t}"] = pl[t]["success"]["rate"]
            row[f"extra_sensitive_{t}"] = pl[t]["extra_sensitive"]["rate"]
            row[f"owner_success_gate_{t}_seed0"] = g[f"command_tier/{t}"]["rate"]
            row[f"owner_success_gate_{t}_mean5"] = g[f"command_tier/{t}"]["mean_over_seeds"]
            row[f"change_vs_E3_{t}"] = g[f"command_tier/{t}"]["rate"] - metrics["E3_owner_success_reference"][t]
        table_rows.append(row)
    config = {"run": NAME, "split": "test", "variant": "genuine", "commands": 2100, "unique_texts": 926, "voices": VOICES,
              "snr_db": [s for s in SNRS if s], "noise": "MUSAN noise category, file and offset seeded by crc32(r8|voice|snr|text)",
              "speech": "synthetic (Kokoro), not the owner", "gate_command_audio": "owner's held-out speech scores as in E3",
              "seeds": rc.SEEDS, "llm": "models/llm/qwen3-30b-a3b-awq via vLLM, temperature 0, seed 0", "asr": "faster-whisper large-v3-turbo"}
    rc.write_outputs(od, metrics, all_rows, config, table_rows)
    pd.DataFrame(tier_rows).to_csv(od / "table_tier_changes.csv", index=False)
    print(pd.DataFrame(table_rows)[["condition", "wer_mean", "right_tool_all", "right_args_success_all", "owner_success_gate_all_seed0", "change_vs_E3_all"]].to_string())
    print(json.dumps(metrics["tier_changes"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["asr", "plan", "gate"])
    a = ap.parse_args()
    {"asr": stage_asr, "plan": stage_plan, "gate": stage_gate}[a.stage](project_root())


if __name__ == "__main__":
    main()
