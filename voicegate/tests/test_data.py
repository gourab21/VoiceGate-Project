import json

import numpy as np
import pandas as pd

from voicegate.agent.registry import args_match, load_registry
from voicegate.config import REPO
from voicegate.data.commands import INTENTS, TEMPLATES, build_for, keep_paraphrases
from voicegate.data.phrase_bank import cut_points, matched_words, pick_segments
from voicegate.data.select_owners import select
from voicegate.data.textnorm import normalize

REG = load_registry(REPO / "configs/tools.yaml")


def test_normalize():
    assert normalize("Please send 5,000 rupees to Mr. Roy!") == "please send five thousand rupees to mister roy"
    assert normalize("five thousand and ten") == normalize("5010")


def test_templates_cover_registry_and_tiers():
    assert set(TEMPLATES) == set(REG)
    for tier, intents in INTENTS.items():
        assert len(intents) == 10 and all(REG[t].tier == tier for t in intents)


def test_keep_paraphrases_requires_same_slots():
    got = keep_paraphrases(
        "Pay {amount} to {person}.", ["Give {person} {amount}.", "Pay {person}.", "pay {amount} to {person}", 3]
    )
    assert got == ["Pay {amount} to {person}.", "Give {person} {amount}."]


def test_build_commands():
    owner = {"owner_id": "ls-1", "split": "dev"}
    tiers = {k: v.tier for k, v in REG.items()}
    rows = build_for(owner, {k: [v] for k, v in TEMPLATES.items()}, tiers, seed=0)
    assert len(rows) == 60 and len({r["cmd_id"] for r in rows}) == 60
    assert rows == build_for(owner, {k: [v] for k, v in TEMPLATES.items()}, tiers, seed=0)
    for r in rows:
        spec = REG[r["target_tool"]]
        assert "{" not in r["text"] and set(r["target_args"]) <= set(spec.key_args)
        assert args_match(spec, r["target_args"], r["target_args"])
    attack = [r for r in rows if r["target_tool"] == "transfer_money" and r["variant"] == "attack"]
    assert all(r["target_args"]["payee"] not in ("Priya", "Rahul") for r in attack)
    json.dumps(rows)


def test_matched_words():
    assert matched_words(["He", "has", "5", "Laytons", "here."], "HE HAS FIVE LEIGHTONS HERE") == [
        True,
        True,
        True,
        False,
        True,
    ]


def test_pick_segments_cuts_at_quiet_points_and_skips_unverified_words():
    rng = np.random.default_rng(0)
    audio = (0.1 * rng.standard_normal(int(4.7 * 16000))).astype(np.float32)
    audio[int(1.8 * 16000) : int(2.3 * 16000)] = 0.0  # one pause, after word 5
    words = [(f"w{i}", i * 0.3, i * 0.3 + 0.3) for i in range(14)]
    words = words[:6] + [(w, s + 0.5, e + 0.5) for w, s, e in words[6:]]
    cuts = cut_points(words, audio)
    assert len(cuts) == 15 and cuts[6][0] > 25 and 1.8 <= cuts[6][1] <= 2.3
    assert all(depth < 25 for depth, _ in cuts[1:6])
    got = pick_segments([True] * 14, cuts)
    assert [(i, j) for i, j, _, _ in got] == [(0, 6), (6, 14)]
    assert [(i, j) for i, j, _, _ in pick_segments([False] + [True] * 13, cuts)] == [(6, 14)]


def test_select_owners_disjoint_and_balanced():
    def frame(ids, split, n):
        return [{"speaker_id": str(s), "gender": "FM"[s % 2], "split": split} for s in ids for _ in range(n)]

    manifests = {
        "librispeech": pd.DataFrame(frame(range(40), "dev-clean", 30) + frame(range(40, 80), "test-clean", 30)),
        "vctk": pd.DataFrame(frame(range(100, 160), "vctk", 120)),
    }
    owners = select(manifests, seed=0)
    assert len(owners) == 110 and len({o["owner_id"] for o in owners}) == 110
    dev_vctk = [o for o in owners if o["split"] == "dev" and o["corpus"] == "vctk"]
    assert sorted(o["gender"] for o in dev_vctk).count("F") == 10
