"""Corpus protocol: an Observer that serves cached scores instead of running models.

A scenario says who is speaking: the genuine owner, a cloner at a given reference length, or a replay attacker.
  passive(ctx):  scores of the command audio (the audio item named by ctx.audio_path)
  respond(...):  scores of the reply to the challenge phrase, looked up for the same phrase:
     genuine -> the owner's own recording of exactly that phrase (latency drawn from the assumed human distribution)
     clone   -> the clone of that phrase in the owner's voice (latency = ASR of the challenge + the cloner's synthesis time)
     replay  -> a replayed recording of the owner saying something else (latency: a short search for a recording)
PROVISIONAL: attacker latencies come from the generation logs (which ran with three jobs sharing the GPU) plus a fixed
ASR time; E5 measures the reply times of the running attacker pipelines instead.
"""

import json
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from voicegate.config import project_root
from voicegate.gate.base import GateContext
from voicegate.gate.challenge import Challenge
from voicegate.gate.content import content_score
from voicegate.gate.latency import attacker_latency, genuine_latency
from voicegate.gate.policy import Reply, Signals

ASR_OVERHEAD_S = 0.3  # transcription time of the offline attacker (assumed)
REPLAY_LATENCY_S = 0.5  # provisional


class Rec(NamedTuple):
    asv_snorm: float
    cm: float
    hyp: str


class ScoreTable:
    def __init__(self, root=None, cm: str = "main", channel: "str | None" = None, asv: str = "ecapa"):
        """`cm` is main or nocodec (clean scores for every item); `channel` swaps in the degraded TEST items (data/scores/ch_<channel>.tsv)."""
        root = root or project_root()
        self.df = pd.read_csv(root / "data/scores/audio_scores.tsv", sep="\t", keep_default_na=False).set_index("id")
        for c in ("asv_snorm", "cm"):
            self.df[c] = pd.to_numeric(self.df[c])
        extra = root / "data/scores/heldout_scores.tsv"
        if extra.exists():  # held-out cloner A-HO (test owners); never part of dev fitting
            h = pd.read_csv(extra, sep="\t", keep_default_na=False).set_index("id")
            for c in ("asv_snorm", "cm"):
                h[c] = pd.to_numeric(h[c])
            self.df = pd.concat([self.df, h.reindex(columns=self.df.columns)])
        if asv == "wavlm":
            self.df["asv_snorm"] = (
                pd.read_csv(root / "data/scores/asv_wavlm.tsv", sep="\t")
                .set_index("id")
                .asv_snorm.reindex(self.df.index)
            )
        if cm == "nocodec":
            self.df["cm"] = (
                pd.read_csv(root / "data/scores/cm_nocodec.tsv", sep="\t").set_index("id").cm.reindex(self.df.index)
            )
        if channel:
            ch = pd.read_csv(root / f"data/scores/ch_{channel}.tsv", sep="\t", keep_default_na=False).set_index("id")
            self.df.loc[ch.index, "cm"] = ch["cm_nocodec" if cm == "nocodec" else "cm_main"]
            self.df.loc[ch.index, "asv_snorm"] = ch.asv_snorm
            has = ch.index[ch.hyp != ""]
            self.df.loc[has, "hyp"] = ch.loc[has, "hyp"]
        self.synth_s: dict[str, float] = {}
        for cloner in ("f5", "xtts", "cosyvoice2", "heldout"):
            res = root / f"data/vgclone/{cloner}/results.jsonl"
            for line in res.read_text().splitlines() if res.exists() else []:
                r = json.loads(line)
                if r.get("ok"):
                    self.synth_s[f"clone:{cloner}:{r['job_id']}"] = r["synth_s"]
        self._rec = {
            i: Rec(float(a), float(c), str(h))
            for i, a, c, h in zip(self.df.index, self.df.asv_snorm, self.df.cm, self.df.hyp, strict=True)
        }
        self.replay_by_owner = {o: g.index.tolist() for o, g in self.df[self.df.role == "replay"].groupby("owner_id")}
        self.duration = {}

    def row(self, item_id: str) -> "Rec":
        return self._rec[item_id]


@dataclass
class Scenario:
    kind: str  # genuine | clone | replay
    cloner: str = ""
    clip_len: int = 0
    seed: int = 0


class CorpusObserver:
    def __init__(self, table: ScoreTable, scenario: Scenario):
        self.t, self.s = table, scenario
        self.rng = np.random.default_rng(scenario.seed)

    def passive(self, ctx: GateContext) -> Signals:
        r = self.t.row(ctx.audio_path)  # in the corpus protocol audio_path is the item id
        return Signals(asv=float(r.asv_snorm), cm=float(r.cm))

    def reply_item(self, ctx: GateContext, ch: Challenge) -> str:
        if self.s.kind == "genuine":
            return f"phrase:{ch.challenge_id}"
        if self.s.kind == "clone":
            return f"clone:{self.s.cloner}:{ch.challenge_id}__{self.s.clip_len}"
        pool = self.t.replay_by_owner[ctx.owner_id]
        return pool[int(self.rng.integers(len(pool)))]

    def respond(self, ctx: GateContext, ch: Challenge, attempt: int) -> Reply:
        item = self.reply_item(ctx, ch)
        r = self.t.row(item)
        if self.s.kind == "genuine":
            lat = genuine_latency(self.rng)
        elif self.s.kind == "clone":
            lat = attacker_latency(self.t.synth_s.get(item, 2.0), ASR_OVERHEAD_S)
        else:
            lat = REPLAY_LATENCY_S
        words = len(ch.phrase.split())
        prompt_s = 0.5 + 0.35 * words  # agent voice reading the prompt, rough
        return Reply(
            asv=float(r.asv_snorm),
            cm=float(r.cm),
            content=content_score(ch.phrase, str(r.hyp)),
            lat=lat,
            added_s=prompt_s + lat + 0.4 * words,
        )
