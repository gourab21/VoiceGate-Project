"""E10 cost: wall-clock and GPU memory per component on an otherwise idle GPU, plus the owner-facing added time per tier from E3.

Components timed (median and p95 over repeated runs, after warm-up): ECAPA embedding, CM scoring (XLSR-AASIST, one 4 s window and a 12 s
clip), ASR (faster-whisper large-v3-turbo) on a 3 s phrase, Kokoro TTS for the challenge prompt, one LLM planning round trip (vLLM,
single request), the fusion + policy decision (CPU). Peak memory is torch.cuda.max_memory_allocated per component; the vLLM server's
footprint is read from nvidia-smi. Needs vLLM serving agent-llm for the LLM line (skipped otherwise).
"""

import json
import subprocess
import time

import numpy as np
import soundfile as sf
import torch
from omegaconf import DictConfig

from voicegate import runlog
from voicegate.config import project_root


def timeit(fn, n: int = 30, warm: int = 3) -> dict:
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t.append(time.perf_counter() - t0)
    return {"median_s": float(np.median(t)), "p95_s": float(np.percentile(t, 95)), "n": n}


def vram(fn_build) -> tuple[object, float]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    obj = fn_build()
    return obj, (torch.cuda.max_memory_allocated() - base) / 1e9


def run(cfg: DictConfig) -> None:
    from voicegate.agent.speech import ASR, AgentVoice
    from voicegate.cm_train.models import build
    from voicegate.cm_train.score import score_files
    from voicegate.gate.asv import SpeakerVerifier
    from voicegate.gate.audio_scores import MAIN_CM

    root = project_root()
    out = runlog.new_run(cfg, ["llm_main", "asr", "ecapa", "kokoro"])
    clip = root / "data/processed/owners/ls-1089/phrases/ls-1089-p01.wav"
    long_clip = root / "data/processed/owners/ls-1089/ref_10.wav"
    res: dict = {"gpu": torch.cuda.get_device_name(0)}
    asv, gb = vram(lambda: SpeakerVerifier(root))
    res["ecapa_embed"] = {**timeit(lambda: asv.embed(clip)), "vram_gb": gb}
    cm, gb = vram(lambda: build("xlsr_aasist", str(root / MAIN_CM)).to("cuda").eval())
    res["cm_xlsr_aasist_phrase"] = {**timeit(lambda: score_files(cm, [str(clip)], batch=1, workers=0)), "vram_gb": gb}
    res["cm_xlsr_aasist_10s_clip"] = timeit(lambda: score_files(cm, [str(long_clip)], batch=1, workers=0))
    cm = None
    asr, gb = vram(lambda: ASR(root / "models/asr/faster-whisper-large-v3-turbo"))
    res["asr_3s_phrase"] = {**timeit(lambda: asr.transcribe(str(clip))), "vram_gb": gb}
    voice, gb = vram(lambda: AgentVoice(root / "models/agent_tts/kokoro"))
    tmp = root / "tmp/e10_prompt.wav"
    res["kokoro_challenge_prompt"] = {
        **timeit(lambda: voice.say("To confirm this action, please repeat: 'angry with himself he'", tmp)),
        "vram_gb": gb,
    }
    tmp.unlink(missing_ok=True)
    try:
        from voicegate.agent.llm import LLMClient

        llm = LLMClient("agent-llm", seed=0, max_tokens=512, enable_thinking=False)
        from voicegate.agent.registry import load_registry, openai_tools
        from voicegate.config import REPO

        tools = openai_tools(load_registry(REPO / "configs/tools.yaml"))
        msgs = [
            {"role": "system", "content": (REPO / "configs/prompts/agent_system.txt").read_text()},
            {"role": "user", "content": "Send fifty rupees to Asha."},
        ]
        res["llm_planning_round"] = timeit(lambda: llm.chat(msgs, tools), n=15, warm=2)
        smi = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=process_name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        res["vllm_server_memory_note"] = smi.strip()
    except Exception as exc:  # noqa: BLE001
        res["llm_planning_round"] = f"skipped: {type(exc).__name__}"
    from voicegate.gate.fusion import FULL, Fusion, design

    f = Fusion.load(root / "checkpoints/fusion/main/full.json")
    row = {n: [0.5] for n in ["asv_cmd", "cm_cmd", "asv_resp", "cm_resp", "content", "lat"]}
    t = []
    for _ in range(2000):
        t0 = time.perf_counter()
        f.proba(design(row, FULL))
        t.append(time.perf_counter() - t0)
    res["fusion_decision_cpu"] = {"median_s": float(np.median(t)), "p95_s": float(np.percentile(t, 95)), "n": 2000}
    m3 = json.loads((root / "results" / cfg.e3_run / "metrics.json").read_text())["voicegate"]["friction"]
    res["added_time_per_tier_s"] = {
        k: {"mean": v["added_s_mean"], "p95": v["added_s_p95"]} for k, v in m3.items() if "added_s_mean" in v
    }
    res["audio_example_s"] = float(sf.info(clip).duration)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    runlog.register(out, cfg, "draft", {"cm_phrase_s": res["cm_xlsr_aasist_phrase"]["median_s"]})
    print(json.dumps(res, indent=1))
