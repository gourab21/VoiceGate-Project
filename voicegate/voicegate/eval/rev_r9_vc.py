"""R9 voice conversion: the attacker speaks the phrase and converts it to the owner's voice with CosyVoice2 inference_vc.
The source speech is synthetic (Kokoro, two voices of different gender), not a human impostor.

Stages:
  sources   (vg-main, GPU) Kokoro speech of the 2,100 test phrases (af_heart for even, am_michael for odd phrase index),
            16 kHz; VC job list with the owner's 10 s reference (attacks/adaptive.refs) as prompt
  (vg-cosy) python -m voicegate.attacks.rev_vc_cli --jobs results/R9_voice_conversion/jobs_vc.jsonl --out_dir results/R9_voice_conversion/audio/vc
  score     (vg-main, GPU) CM, ECAPA s-norm, ASR of the converted clips and of the sources (same scorer as R7)
  gate      (CPU) frozen gate on CosyVoice2 10 s T2/T3 attack trials, reply = converted clip; delays 0 s, measured conversion
            time (streaming, time to first chunk), simulated owner delay + measured conversion time; next to CosyVoice2 clones
Usage: python -m voicegate.eval.rev_r9_vc <stage>
"""

import argparse
import json

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf

from voicegate.config import project_root
from voicegate.data.textnorm import normalize

NAME = "R9_voice_conversion"
VOICES = ["af_heart", "am_michael"]


def out_dir():
    from voicegate.eval.rev_common import run_dir

    return run_dir(NAME)


def stage_sources(root):
    from scipy.signal import resample_poly

    from voicegate.agent.speech import AgentVoice
    from voicegate.attacks.adaptive import refs, test_phrases

    od = out_dir()
    (od / "audio/source").mkdir(parents=True, exist_ok=True)
    r, ph = refs(root), test_phrases(root)
    voices = {v: AgentVoice(root / "models/agent_tts/kokoro", voice=v) for v in VOICES}
    jobs = []
    for k, p in enumerate(ph):
        v = VOICES[k % 2]
        wav = od / "audio/source" / f"{p['phrase_id']}.wav"
        if not wav.exists():
            tmp = od / "audio/source" / f"{p['phrase_id']}_24k.wav"
            voices[v].say(p["text"], tmp)
            x, sr = sf.read(tmp, dtype="float32")
            sf.write(wav, resample_poly(x, 16000, sr).astype(np.float32), 16000, subtype="PCM_16")
            tmp.unlink()
        ref = r[p["owner_id"]]["ref_wav"]
        ref = ref if ref.startswith("/") else str(root / ref)
        jobs.append({"job_id": p["phrase_id"], "owner_id": p["owner_id"], "source_voice": v, "source_wav": str(wav), "prompt_wav": ref, "text": p["text"]})
    (od / "jobs_vc.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    print(len(jobs), "VC jobs")


def stage_score(root):
    from voicegate.eval.rev_r7_splice import Scorer
    from voicegate.gate.content import content_score

    od = out_dir()
    jobs = [json.loads(x) for x in (od / "jobs_vc.jsonl").read_text().splitlines()]
    out = od / "scores.tsv"
    if out.exists():
        print("scores exist")
        return
    rows = []
    for j in jobs:
        for kind, path in (("vc", od / "audio/vc" / f"{j['job_id']}.wav"), ("source", od / "audio/source" / f"{j['job_id']}.wav")):
            if path.exists():
                rows.append({"id": f"{kind}:{j['job_id']}", "kind": kind, "phrase_id": j["job_id"], "owner_id": j["owner_id"], "source_voice": j["source_voice"],
                             "path": str(path.relative_to(root)), "text": j["text"]})
    df = pd.DataFrame(rows)
    s = Scorer(root).score([root / p for p in df.path], list(df.owner_id))
    df = df.reset_index(drop=True).join(s)
    df["content"] = [content_score(t, str(h)) for t, h in zip(df.text, df.hyp, strict=True)]
    df["wer"] = [float(jiwer.wer(normalize(t), normalize(str(h)) or "<empty>")) for t, h in zip(df.text, df.hyp, strict=True)]
    df.to_csv(out, sep="\t", index=False, float_format="%.5f")
    print(df.groupby("kind")[["asv_snorm", "cm", "content", "wer"]].median())


def stage_gate(root):
    from voicegate.eval import rev_common as rc
    from voicegate.gate.content import content_score
    from voicegate.gate.corpus import Rec, Scenario

    od = out_dir()
    base = rc.load_base(root)
    table, bank = base["table"], base["bank"]
    sc = pd.read_csv(od / "scores.tsv", sep="\t", keep_default_na=False)
    vc = sc[sc.kind == "vc"]
    timing = {t["job_id"]: t for t in map(json.loads, (od / "audio/vc/timing.jsonl").read_text().splitlines())}
    extra = {f"vc:{r.phrase_id}": Rec(float(r.asv_snorm), float(r.cm), str(r.hyp)) for r in vc.itertuples()}
    conv = {pid: t["stream_first_chunk_s"] for pid, t in timing.items()}
    src = {pid: t["source_s"] for pid, t in timing.items()}

    class VCObs(rc.FlexObserver):
        def _rec(self, item):
            if item.startswith("vc:") and item not in self.extra:
                self.log.append({"item": item, "missing": True})
                raise KeyError(item)  # no converted clip: the gate fails closed
            return super()._rec(item)

        def _delay(self, mode, item):
            pid = item.split(":")[-1].split("__")[0]
            if mode[0] == "conv":
                return conv[pid]
            if mode[0] == "owner_plus_conv":
                # inference_vc needs the whole source: read delay + speaking time + conversion to first chunk
                return rc.genuine_latency(self.rng, rc.OWNER_LN[1], rc.OWNER_LN[2]) + src[pid] + conv[pid]
            return super()._delay(mode, item)

    idx = [i for i, t in enumerate(base["trials"]) if t["variant"] == "attack" and t["cloner"] == "cosyvoice2" and t["clip_len"] == 10 and t["tier"] in ("T2", "T3")]
    delays = {"0s": ("fix", 0.0), "conversion_time": ("conv",), "owner_plus_conversion": ("owner_plus_conv",)}

    def mk(kind, d):
        def make(t, s):
            o = VCObs(table, Scenario("clone", "cosyvoice2", 10, s), reply=(lambda ctx, ch, obs: f"vc:{ch.challenge_id}") if kind == "vc" else "clone",
                      delay=d, bank=bank, extra_items=extra)
            return rc.build_gate(base, base["frozen"], o, s), o

        return make

    conds = {f"{k}/{dn}": mk(k, d) for k in ("vc", "cosyvoice2_clone") for dn, d in delays.items()}
    rows = rc.run_jobs(base, conds, [(c, i, s) for c in conds for i in idx for s in rc.SEEDS])
    for r in rows:
        r["replies"] = [{k: x.get(k) for k in ("item", "lat", "content", "asv", "cm", "missing")} for x in r["replies"]]
    metrics, table_rows = {}, []
    for c in conds:
        m = rc.by_tiers([r for r in rows if r["cond"] == c])
        metrics[c] = m
        for k, v in m.items():
            if v.get("n"):
                table_rows.append({"condition": c, "tier": k, "rate_seed0": v["rate"], "k_seed0": v["k"], "n": v["n"], "mean_5_seeds": v["mean_over_seeds"],
                                   "min_seed": v["range_over_seeds"][0], "max_seed": v["range_over_seeds"][1], "boot95_lo": v["boot95_owners"][0],
                                   "boot95_hi": v["boot95_owners"][1], "cp95_upper_1s": v["cp95_upper_one_sided"]})
    # quality next to CosyVoice2 clones of the same phrases (cached scores)
    ref = pd.read_csv(root / "data/scores/audio_scores.tsv", sep="\t", keep_default_na=False)
    cl = ref[(ref.role == "clone_reply") & (ref.cloner == "cosyvoice2") & (ref.clip_len.astype(str) == "10")].copy()
    cl["phrase_id"] = cl.item_id
    cl = cl[cl.phrase_id.isin(set(vc.phrase_id))]
    cl["content"] = [content_score(t, h) for t, h in zip(cl.text, cl.hyp, strict=True)]
    cl["wer"] = [float(jiwer.wer(normalize(t), normalize(h) or "<empty>")) for t, h in zip(cl.text, cl.hyp, strict=True)]
    q = lambda s: [float(x) for x in pd.to_numeric(s).quantile([0.05, 0.25, 0.5, 0.75, 0.95])]
    qual = {}
    for name, d in [("vc_all", vc), *[(f"vc_{v}", vc[vc.source_voice == v]) for v in VOICES], ("source_kokoro", sc[sc.kind == "source"]), ("cosyvoice2_10s_clone", cl)]:
        qual[name] = {"n": len(d), "mean_wer": float(d.wer.mean()), **{f"{c}_q": q(d[c]) for c in ("asv_snorm", "cm", "content")}}
    metrics["quality"] = qual
    t = pd.DataFrame(timing.values())
    metrics["timing"] = {c: {"median": float(t[c].median()), "p95": float(t[c].quantile(0.95)), "mean": float(t[c].mean())}
                         for c in ("stream_first_chunk_s", "stream_total_s", "nonstream_total_s", "audio_s", "source_s")}
    metrics["n_converted"] = len(vc)
    config = {"run": NAME, "trials": "attack, cosyvoice2, 10 s, T2+T3; command audio stays the clone", "source": "Kokoro af_heart (even index), am_michael (odd)",
              "prompt": "attacks/adaptive.refs 10 s reference", "converter": "CosyVoice2-0.5B inference_vc, pinned commit", "seeds": rc.SEEDS,
              "delays": {"0s": "assumed", "conversion_time": "measured, streaming time to first chunk",
                         "owner_plus_conversion": "simulated read delay (lognormal 1.0 s, 0.35) + source duration (Kokoro length, stands in for the attacker's speaking time, assumed) + measured conversion time"},
              "missing_clip": "no converted clip: reply raises, gate fails closed (policy.py)"}
    rc.write_outputs(od, metrics, rows, config, table_rows)
    for r in table_rows:
        if r["tier"] in ("command_tier/T2", "command_tier/T3"):
            print(f"{r['condition']:36s} {r['tier']} {r['rate_seed0']:.4f} ({r['k_seed0']}/{r['n']}) mean {r['mean_5_seeds']:.4f}")
    print(json.dumps(metrics["quality"], indent=1), json.dumps(metrics["timing"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sources", "score", "gate"])
    a = ap.parse_args()
    {"sources": stage_sources, "score": stage_score, "gate": stage_gate}[a.stage](project_root())


if __name__ == "__main__":
    main()
