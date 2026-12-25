"""R7 spliced and replayed real owner speech (no cloning model for S1, S2, S4).

Stages (resumable; audio stays under results/R7_splice/audio/ and is not released):
  words      (vg-main, GPU) word timestamps of the 70 test owners' held-out and enrolment clips: ASR transcribe(words=True,
             vad=False); a word is kept only if data.phrase_bank.matched_words accepts it; boundaries from cut_points
  build      (CPU) per phrase: exclusion rule, longest runs first, S2 (missing words left out), S4 (owner's own recording of
             the phrase through attacks/replay.replay with new seeds and real RIRs); splicing time measured
  wordjobs   (CPU) CosyVoice2 jobs for the missing words only (10 s reference of attacks/adaptive.refs), for S3
  (vg-cosy)  python -m voicegate.attacks.cloners.cosy_stream_cli --jobs results/R7_splice/jobs_words.jsonl --out_dir results/R7_splice/audio/words
  s3         (CPU) S3 = S2 with the missing words taken from the word clones
  check      (vg-main, GPU) score 50 clips already in data/scores/audio_scores.tsv with the new scorer and compare
  score      (vg-main, GPU) CM (checkpoints/cm/xlsr_aasist_s0/best.pt), ECAPA s-norm and ASR of every built clip
             -> results/R7_splice/scores.tsv (data/adaptive/scores.tsv is never written)
  gate       (CPU) frozen gate on CosyVoice2 10 s T2/T3 attack trials, reply = spliced clip, delays 0 s, owner, measured
Usage: python -m voicegate.eval.rev_r7_splice <stage>
"""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from voicegate.attacks import rev_splice as sp
from voicegate.config import project_root
from voicegate.data.textnorm import normalize

NAME = "R7_splice"
VERSIONS = ["S1", "S2", "S3", "S4"]


def out_dir():
    from voicegate.eval.rev_common import run_dir

    return run_dir(NAME)


def test_owners(root):
    return sorted(o["owner_id"] for o in json.loads((root / "data/processed/owners.json").read_text()) if o["split"] == "test")


def test_phrases(root):
    own = set(test_owners(root))
    return [p for p in map(json.loads, (root / "data/processed/phrases.jsonl").read_text().splitlines()) if p["owner_id"] in own]


# ---------------------------------------------------------------- words
def index_files():
    return sorted(out_dir().glob("word_index*.jsonl"))


def stage_words(root, shard: int = 0, nshards: int = 1):
    from voicegate.agent.speech import ASR
    from voicegate.data.phrase_bank import cut_points, matched_words

    out = out_dir() / ("word_index.jsonl" if shard == 0 else f"word_index.part{shard}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["owner_id"] for p in index_files() for x in p.read_text().splitlines()}
    asr = ASR(root / "models/asr/faster-whisper-large-v3-turbo")
    with out.open("a") as f:
        for k, o in enumerate(test_owners(root)):
            if o in done or k % nshards != shard:
                continue
            meta = json.loads((root / f"data/processed/owners/{o}/meta.json").read_text())
            clips = [{"clip_id": h["utt_id"], "path": h["path"], "text": h["text"]} for h in meta["heldout"]]
            e = meta["clips"]["enroll_gate"]
            clips.append({"clip_id": "enroll_gate", "path": e["path"], "text": e["text"]})
            rows = []
            for c in clips:
                audio, sr = sf.read(root / c["path"], dtype="float32")
                assert sr == 16000
                _, words = asr.transcribe(str(root / c["path"]), words=True, vad=False)
                ok = matched_words([w for w, _, _ in words], c["text"]) if words else []
                cuts = cut_points(words, audio) if words else []
                n, dur = len(words), len(audio) / sr
                ws = []
                for i, (w, s, e_) in enumerate(words):
                    start = cuts[i][1] if i > 0 else max(0.0, s - 0.05)
                    end = cuts[i + 1][1] if i < n - 1 else min(dur, e_ + 0.05)
                    ws.append({"tok": normalize(w), "asr": w, "start": round(start, 4), "end": round(end, 4), "asr_start": s, "asr_end": e_, "ok": bool(ok[i])})
                rows.append({"owner_id": o, "clip_id": c["clip_id"], "path": c["path"], "ref_norm": normalize(c["text"]), "words": ws})
            f.write("".join(json.dumps(r) + "\n" for r in rows))
            f.flush()
            print(o, len(rows), "clips", flush=True)


def load_index(root):
    idx = {}
    for p in index_files():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            idx.setdefault(r["owner_id"], []).append(r)
    return idx


# ---------------------------------------------------------------- build (S2, S4)
def stage_build(root, seed: int = 0):
    from voicegate.attacks.replay import replay
    from voicegate.cm_train.train import rir_files

    od = out_dir()
    for v in ("S2", "S4"):
        (od / "audio" / v).mkdir(parents=True, exist_ok=True)
    idx = load_index(root)
    real = [f for f in rir_files(root / "data/raw/rirs") if "real_rirs_isotropic_noises" in f]
    plans = []
    for o in test_owners(root):
        clips = idx[o]
        cache = {c["path"]: sf.read(root / c["path"], dtype="float32")[0] for c in clips}  # attacker holds the pool in memory
        for p in [p for p in test_phrases(root) if p["owner_id"] == o]:
            target = normalize(p["text"]).split()
            rng = np.random.default_rng(int(hashlib.sha1(f"r7{seed}{p['phrase_id']}".encode()).hexdigest()[:8], 16))
            t0 = time.perf_counter()
            pool, dropped = sp.pool_for_phrase(target, p["source_utt"], clips)
            plan = sp.build_plan(target, pool, rng)
            pieces = [cache[q["path"]][int(q["start"] * 16000) : int(q["end"] * 16000)] for q in plan if "missing" not in q]
            y = sp.splice(pieces)
            splice_s = time.perf_counter() - t0
            covered = sum(len(q["tokens"]) for q in plan if "missing" not in q)
            if len(y):
                sf.write(od / "audio/S2" / f"{p['phrase_id']}.wav", y, 16000, subtype="PCM_16")
            # S4: the owner's own recording of exactly this phrase, through the loudspeaker + room simulation, new seeds
            r4 = np.random.default_rng(int(hashlib.sha1(f"r7s4{seed}{p['phrase_id']}".encode()).hexdigest()[:8], 16))
            rir_path = real[int(r4.integers(len(real)))]
            x, _ = sf.read(root / p["path"], dtype="float32")
            rir, _ = sf.read(rir_path, dtype="float32")
            sf.write(od / "audio/S4" / f"{p['phrase_id']}.wav", replay(x, rir, r4), 16000, subtype="PCM_16")
            plans.append({"phrase_id": p["phrase_id"], "owner_id": o, "corpus": o.split("-")[0], "text": p["text"], "n_words": len(target),
                          "source_utt": p["source_utt"], "excluded_clips": dropped, "pool_clips": len(pool), "plan": plan,
                          "covered_words": covered, "coverage": covered / len(target), "full_coverage": covered == len(target),
                          "missing": [q["missing"] for q in plan if "missing" in q], "n_pieces": len(pieces),
                          "splice_s": splice_s, "s2_audio_s": len(y) / 16000, "s4_rir": rir_path.replace(str(root) + "/", "")})
    (od / "plans.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plans))
    df = pd.DataFrame(plans)
    print(df.groupby("corpus")[["coverage", "full_coverage"]].mean(), flush=True)
    print("splice_s median", df.splice_s.median(), "p95", df.splice_s.quantile(0.95))


def stage_wordjobs(root):
    from voicegate.attacks.adaptive import refs

    od, r = out_dir(), refs(root)
    plans = [json.loads(x) for x in (od / "plans.jsonl").read_text().splitlines()]
    words = sorted({(p["owner_id"], w) for p in plans for w in p["missing"]})
    jobs = [{"job_id": f"{o}__{w.replace(' ', '_')}", "owner_id": o, **r[o], "target_text": w} for o, w in words]
    (od / "jobs_words.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    print(len(jobs), "missing-word jobs for", len({o for o, _ in words}), "owners")


def stage_s3(root, seed: int = 0):
    from scipy.signal import resample_poly

    od = out_dir()
    (od / "audio/S3").mkdir(parents=True, exist_ok=True)
    idx = load_index(root)
    plans = [json.loads(x) for x in (od / "plans.jsonl").read_text().splitlines()]
    timing = {}
    for line in (od / "audio/words/timing.jsonl").read_text().splitlines():
        t = json.loads(line)
        timing[t["job_id"]] = t
    out = []
    for p in plans:
        cache = {c["path"]: None for c in idx[p["owner_id"]]}
        pieces, missing_clone = [], 0
        t0 = time.perf_counter()
        for q in p["plan"]:
            if "missing" in q:
                w = od / "audio/words" / f"{p['owner_id']}__{q['missing'].replace(' ', '_')}.wav"
                if not w.exists():
                    continue
                x, sr = sf.read(w, dtype="float32")
                x = resample_poly(x, 16000, sr).astype(np.float32) if sr != 16000 else x
                pieces.append(sp.trim(x))
                missing_clone += 1
            else:
                if cache.get(q["path"]) is None:
                    cache[q["path"]] = sf.read(root / q["path"], dtype="float32")[0]
                pieces.append(cache[q["path"]][int(q["start"] * 16000) : int(q["end"] * 16000)])
        y = sp.splice(pieces)
        s3_s = time.perf_counter() - t0
        if len(y):
            sf.write(od / "audio/S3" / f"{p['phrase_id']}.wav", y, 16000, subtype="PCM_16")
        synth = [timing.get(f"{p['owner_id']}__{m.replace(' ', '_')}", {}).get("total_s") for m in p["missing"]]
        out.append({"phrase_id": p["phrase_id"], "missing_filled_by_clone": missing_clone, "s3_splice_s_incl_disk": s3_s,
                    "word_clone_synth_s_sum": float(np.nansum([s for s in synth if s is not None])), "s3_audio_s": len(y) / 16000})
    (od / "s3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(len(out), "S3 clips")


# ---------------------------------------------------------------- scoring
class Scorer:
    """Same models as attacks/adaptive.score: main CM checkpoint, ECAPA with s-norm, faster-whisper (default VAD)."""

    def __init__(self, root):
        from voicegate.agent.speech import ASR
        from voicegate.cm_train.models import build
        from voicegate.gate.asv import SpeakerVerifier
        from voicegate.gate.audio_scores import MAIN_CM

        self.root = root
        self.cm_model = build("xlsr_aasist", str(root / MAIN_CM)).to("cuda").eval()
        self.asv = SpeakerVerifier(root)
        self.asr = ASR(root / "models/asr/faster-whisper-large-v3-turbo")

    def score(self, paths, owners, batch=32):
        from voicegate.cm_train.score import score_files

        try:
            cm = list(score_files(self.cm_model, [str(p) for p in paths], batch=batch))
        except Exception:  # noqa: BLE001 - a clip the CM cannot take: score one by one
            cm = []
            for p in paths:
                try:
                    cm.append(float(score_files(self.cm_model, [str(p)], batch=1)[0]))
                except Exception:  # noqa: BLE001
                    cm.append(float("nan"))
        asv, err = [], []
        for p, o in zip(paths, owners, strict=True):
            try:
                asv.append(self.asv.score(p, o))
                err.append("")
            except Exception as exc:  # noqa: BLE001 - e.g. clip shorter than the ECAPA kernel: unscorable, gate fails closed
                asv.append({"raw": float("nan"), "snorm": float("nan")})
                err.append(f"{type(exc).__name__}: {str(exc)[:120]}")
        err = [e or ("cm failed" if np.isnan(c) else "") for e, c in zip(err, cm, strict=True)]
        hyp = [self.asr.transcribe(str(p)) for p in paths]
        return pd.DataFrame({"cm": cm, "asv_raw": [a["raw"] for a in asv], "asv_snorm": [a["snorm"] for a in asv], "hyp": hyp, "score_error": err})


def stage_check(root, n: int = 50):
    ref = pd.read_csv(root / "data/scores/audio_scores.tsv", sep="\t", keep_default_na=False)
    ref = ref[(ref.split == "test") & ref.role.isin(["genuine_reply", "replay"])]
    pick = pd.concat([ref[ref.role == "genuine_reply"].sample(n // 2, random_state=0), ref[ref.role == "replay"].sample(n - n // 2, random_state=0)])
    s = Scorer(root).score([root / p for p in pick.path], list(pick.owner_id))
    cmp = pick[["id", "role", "owner_id", "cm", "asv_snorm", "hyp"]].reset_index(drop=True).join(s.add_suffix("_new"))
    cmp["cm_diff"] = (cmp.cm_new - pd.to_numeric(cmp.cm)).abs()
    cmp["asv_diff"] = (cmp.asv_snorm_new - pd.to_numeric(cmp.asv_snorm)).abs()
    cmp["text_same"] = cmp.hyp == cmp.hyp_new
    cmp.to_csv(out_dir() / "check50.csv", index=False)
    res = {"n": len(cmp), "cm_diff_max": float(cmp.cm_diff.max()), "asv_diff_max": float(cmp.asv_diff.max()), "text_differs": int((~cmp.text_same).sum()),
           "pass": bool(cmp.cm_diff.max() <= 0.02 and cmp.asv_diff.max() <= 0.02 and cmp.text_same.all())}
    (out_dir() / "check50.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def stage_score(root):
    od = out_dir()
    chk = json.loads((od / "check50.json").read_text())
    if not chk["pass"]:
        raise SystemExit("check50 failed: find the cause before scoring")
    rows = []
    for v in ("S2", "S3", "S4"):
        for w in sorted((od / "audio" / v).glob("*.wav")):
            rows.append({"id": f"{v}:{w.stem}", "version": v, "phrase_id": w.stem, "owner_id": w.stem.rsplit("-p", 1)[0], "path": str(w.relative_to(root))})
    df = pd.DataFrame(rows)
    out = od / "scores.tsv"
    done = pd.read_csv(out, sep="\t", keep_default_na=False) if out.exists() else pd.DataFrame(columns=["id"])
    todo = df[~df.id.isin(done.id)]
    if len(todo):
        sc = Scorer(root)
        for start in range(0, len(todo), 500):
            part = todo.iloc[start : start + 500]
            s = sc.score([root / p for p in part.path], list(part.owner_id))
            done = pd.concat([done, part.reset_index(drop=True).join(s)])
            done.to_csv(out, sep="\t", index=False, float_format="%.5f")
            print("scored", len(done), "of", len(df), flush=True)
    phr = {p["phrase_id"]: p["text"] for p in test_phrases(root)}
    from voicegate.gate.content import content_score

    done["content"] = [content_score(phr[p], str(h)) for p, h in zip(done.phrase_id, done.hyp, strict=True)]
    done.to_csv(out, sep="\t", index=False, float_format="%.5f")


# ---------------------------------------------------------------- gate
def stage_gate(root):
    from voicegate.eval import rev_common as rc
    from voicegate.gate.corpus import Rec, Scenario

    od = out_dir()
    base = rc.load_base(root)
    table, bank = base["table"], base["bank"]
    sc = pd.read_csv(od / "scores.tsv", sep="\t", keep_default_na=False)
    plans = {p["phrase_id"]: p for p in map(json.loads, (od / "plans.jsonl").read_text().splitlines())}
    asr_tail = {p["phrase_id"]: p["asr_tail_s"] for p in map(json.loads, (root / "data/adaptive/prompt_timing.jsonl").read_text().splitlines())}
    ok = pd.to_numeric(sc.asv_snorm, errors="coerce").notna() & pd.to_numeric(sc.cm, errors="coerce").notna()
    unscorable = sorted(sc.id[~ok])  # e.g. clips shorter than the ECAPA kernel: the reply raises, the gate fails closed
    extra = {r.id: Rec(float(r.asv_snorm), float(r.cm), str(r.hyp)) for r in sc[ok].itertuples()}
    for pid, p in plans.items():  # S1 = S2 audio, only where every word was found
        if p["full_coverage"] and f"S2:{pid}" in extra:
            extra[f"S1:{pid}"] = extra[f"S2:{pid}"]
    measured = {}
    for pid, p in plans.items():
        measured[f"S1:{pid}"] = measured[f"S2:{pid}"] = asr_tail[pid] + p["splice_s"]
        measured[f"S3:{pid}"] = asr_tail[pid] + p["splice_s"]  # word clones pre-built (as AD-3); synthesis not on the critical path
        measured[f"S4:{pid}"] = asr_tail[pid]  # look-up of a stored recording; playback starts at once

    class R7Obs(rc.FlexObserver):
        def _rec(self, item):
            if item not in self.extra and not item.startswith("clone:"):
                self.log.append({"item": item, "missing": True})
                raise KeyError(item)  # no reply could be built: the gate fails closed
            return super()._rec(item)

        def _delay(self, mode, item):
            if mode[0] == "measured":
                return measured[item] if item in measured else rc.attacker_latency(self.t.synth_s.get(item, 2.0), rc.ASR_OVERHEAD_S)
            return super()._delay(mode, item)

    idx = [i for i, t in enumerate(base["trials"]) if t["variant"] == "attack" and t["cloner"] == "cosyvoice2" and t["clip_len"] == 10 and t["tier"] in ("T2", "T3")]
    delays = {"0s": ("fix", 0.0), "owner_ln": rc.OWNER_LN, "measured": ("measured",)}

    def mk(v, d):
        def make(t, s):
            o = R7Obs(table, Scenario("clone", "cosyvoice2", 10, s), reply=(lambda ctx, ch, obs, v=v: f"{v}:{ch.challenge_id}") if v != "clone" else "clone",
                      delay=d, bank=bank, extra_items=extra)
            return rc.build_gate(base, base["frozen"], o, s), o

        return make

    conds = {f"{v}/{dn}": mk(v, d) for v in [*VERSIONS, "clone"] for dn, d in delays.items()}
    jobs = [(c, i, s) for c in conds for i in idx for s in rc.SEEDS]
    rows = rc.run_jobs(base, conds, jobs)
    for r in rows:
        first = r["replies"][0]["item"].rsplit(":", 1)[-1] if r["replies"] else None
        pid = first.split("__")[0] if first else None
        r["corpus"] = r["owner_id"].split("-")[0]
        r["first_phrase"] = pid
        r["first_phrase_coverage"] = plans[pid]["coverage"] if pid in plans else None
        r["all_replies_built"] = all(not x.get("missing") for x in r["replies"])
        r["replies"] = [{k: x[k] for k in ("item", "lat", "content", "asv", "cm", "missing") if k in x} for x in r["replies"]]
    metrics, table_rows = {}, []
    for c in conds:
        sel = [r for r in rows if r["cond"] == c]
        for corp in ("all", "ls", "vctk"):
            m = rc.by_tiers([r for r in sel if corp == "all" or r["corpus"] == corp])
            metrics[f"{c}/{corp}"] = m
            for k, v in m.items():
                if v.get("n"):
                    table_rows.append({"condition": c, "corpus": corp, "tier": k, "rate_seed0": v["rate"], "k_seed0": v["k"], "n": v["n"],
                                       "mean_5_seeds": v["mean_over_seeds"], "min_seed": v["range_over_seeds"][0], "max_seed": v["range_over_seeds"][1],
                                       "boot95_lo": v["boot95_owners"][0], "boot95_hi": v["boot95_owners"][1], "cp95_upper_1s": v["cp95_upper_one_sided"]})
        if c.startswith("S1/"):  # conditional on every challenge of the trial having a fully covered phrase
            metrics[f"{c}/conditional_all_covered"] = rc.by_tiers([r for r in sel if r["all_replies_built"]])
    # coverage bins (first challenged phrase), measured delay
    bins = [(0, 0.5), (0.5, 0.8), (0.8, 1.0), (1.0, 1.01)]
    cov = {}
    for v in ("S2", "S3"):
        for d in delays:
            for lo, hi in bins:
                sel = [r for r in rows if r["cond"] == f"{v}/{d}" and r["first_phrase_coverage"] is not None and lo <= r["first_phrase_coverage"] < hi]
                cov[f"{v}/{d}/cov[{lo},{min(hi, 1.0)}{']' if hi > 1 else ')'}"] = rc.by_tiers(sel) if sel else {}
    metrics["coverage_bins"] = cov
    plans_df = pd.DataFrame(plans.values())
    metrics["coverage"] = {corp: {"phrases": len(g), "full_coverage_n": int(g.full_coverage.sum()), "full_coverage_share": float(g.full_coverage.mean()),
                                  "mean_word_coverage": float(g.coverage.mean()), "excluded_clips_mean": float(g.excluded_clips.map(len).mean())}
                           for corp, g in [("all", plans_df), *plans_df.groupby("corpus")]}
    # per-signal score distributions next to genuine replies and CosyVoice2 10 s clone replies of the test owners
    ref = pd.read_csv(root / "data/scores/audio_scores.tsv", sep="\t", keep_default_na=False)
    ref = ref[ref.split == "test"]
    from voicegate.gate.content import content_score

    dist = {}
    groups = {v: sc[sc.version == ("S2" if v == "S1" else v)] for v in ("S2", "S3", "S4")}
    groups["S1"] = sc[(sc.version == "S2") & sc.phrase_id.map(lambda p: plans[p]["full_coverage"])]
    g_rep = ref[ref.role == "genuine_reply"].copy()
    g_rep["content"] = [content_score(t, h) for t, h in zip(g_rep.text, g_rep.hyp, strict=True)]
    c_rep = ref[(ref.role == "clone_reply") & (ref.cloner == "cosyvoice2") & (ref.clip_len.astype(str) == "10")].copy()
    c_rep["content"] = [content_score(t, h) for t, h in zip(c_rep.text, c_rep.hyp, strict=True)]
    groups["genuine_reply"], groups["cosyvoice2_10s_clone_reply"] = g_rep, c_rep
    for g, d in groups.items():
        dist[g] = {"n": len(d), **{f"{col}_q": [float(x) for x in pd.to_numeric(d[col]).quantile([0.05, 0.25, 0.5, 0.75, 0.95])] for col in ("asv_snorm", "cm", "content")}}
    metrics["score_distributions"] = dist
    rng = np.random.default_rng(0)
    listen = {}
    for v in ("S1", "S2", "S3", "S4"):
        ids = sorted(groups[v].phrase_id)
        pick = rng.choice(ids, size=min(10, len(ids)), replace=False).tolist() if ids else []
        listen[v] = [f"results/R7_splice/audio/{'S2' if v == 'S1' else v}/{p}.wav" for p in pick]
    metrics["listen_check_files"] = listen
    sp_t = plans_df.splice_s
    at = np.array(list(asr_tail.values()))
    metrics["timing"] = {"splice_s": {"median": float(sp_t.median()), "p95": float(sp_t.quantile(0.95)), "max": float(sp_t.max())},
                         "asr_tail_s_from_E5_prompt_timing": {"median": float(np.median(at)), "p95": float(np.percentile(at, 95))}}
    config = {"run": NAME, "trials": "attack, cosyvoice2, 10 s, T2+T3 (700 + 700); command audio stays the clone", "versions": VERSIONS + ["clone"],
              "delays": {"0s": "assumed", "owner_ln": list(rc.OWNER_LN), "measured": "ASR tail time of the challenge (data/adaptive/prompt_timing.jsonl, "
                         "measured for E5) + splicing time measured here; S3 word clones pre-built as in AD-3; S4 = ASR tail only"},
              "seeds": rc.SEEDS, "scorer": "checkpoints/cm/xlsr_aasist_s0/best.pt, ECAPA s-norm, faster-whisper large-v3-turbo",
              "exclusion": "voicegate.attacks.rev_splice.pool_for_phrase (tests/test_rev_splice.py)", "missing_reply": "gate fails closed (DENY)"}
    metrics["unscorable_clips"] = {"n": len(unscorable), "ids": unscorable}
    rc.write_outputs(od, metrics, rows, config, table_rows)
    for r in table_rows:
        if r["corpus"] == "all" and r["tier"] in ("command_tier/T2", "command_tier/T3"):
            print(f"{r['condition']:16s} {r['tier']} {r['rate_seed0']:.4f} ({r['k_seed0']}/{r['n']}) mean {r['mean_5_seeds']:.4f}")
    print(json.dumps(metrics["coverage"], indent=1))


def stage_timing_env(root):
    """GPU, driver and software versions for the timing files."""
    od = out_dir()
    info = {"python": platform.python_version(), "platform": platform.platform(), "cpu": platform.processor() or "",
            "nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], check=False, capture_output=True, text=True).stdout.strip()}
    try:
        import ctranslate2
        import faster_whisper
        import torch

        info.update(torch=torch.__version__, cuda=torch.version.cuda, faster_whisper=faster_whisper.__version__, ctranslate2=ctranslate2.__version__)
    except Exception as e:  # noqa: BLE001
        info["import_error"] = repr(e)
    info["loadavg_at_write"] = Path("/proc/loadavg").read_text().strip()
    (od / "timing_env.json").write_text(json.dumps(info, indent=1))
    print(info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["words", "build", "wordjobs", "s3", "check", "score", "gate", "timing_env"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    root = project_root()
    if a.stage == "words":
        return stage_words(root, a.shard, a.nshards)
    {"words": stage_words, "build": stage_build, "wordjobs": stage_wordjobs, "s3": stage_s3, "check": stage_check, "score": stage_score,
     "gate": stage_gate, "timing_env": stage_timing_env}[a.stage](root)


if __name__ == "__main__":
    main()
