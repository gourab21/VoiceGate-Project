"""Tests for the R7 splicing attacker: the exclusion rule above all."""

import numpy as np

from voicegate.attacks.rev_splice import build_plan, contains_seq, pool_for_phrase, splice


def clip(cid, ref, toks=None, ok=None):
    toks = toks if toks is not None else ref.split()
    ok = ok if ok is not None else [True] * len(toks)
    return {"clip_id": cid, "path": f"{cid}.wav", "ref_norm": ref,
            "words": [{"tok": t, "start": 0.5 * i, "end": 0.5 * i + 0.4, "ok": o} for i, (t, o) in enumerate(zip(toks, ok, strict=True))]}


def test_contains_seq():
    assert contains_seq(["a", "b", "c", "d"], ["b", "c"])
    assert not contains_seq(["a", "b", "c", "d"], ["b", "d"])
    assert not contains_seq(["a"], [])


def test_exclusion_removes_source_and_any_clip_with_the_phrase():
    phrase = ["the", "cat", "sat", "down"]
    clips = [
        clip("src", "today the cat sat down quickly"),  # source utterance
        clip("other_with_phrase", "and then the cat sat down again"),  # contains the phrase as a word sequence
        clip("asr_only", "x y z", toks=["well", "the", "cat", "sat", "down"]),  # only the recognised words contain it
        clip("partial", "the cat ran and sat down"),  # has the words, not the sequence
        clip("unrelated", "hello world"),
    ]
    keep, dropped = pool_for_phrase(phrase, "src", clips)
    assert sorted(dropped) == ["asr_only", "other_with_phrase", "src"]
    assert [c["clip_id"] for c in keep] == ["partial", "unrelated"]
    # the true answer can no longer be played as one run
    plan = build_plan(phrase, keep, np.random.default_rng(0))
    assert all(len(p.get("tokens", [])) < len(phrase) for p in plan)


def test_plan_prefers_long_runs_and_reports_missing():
    pool = [clip("a", "the cat ran"), clip("b", "sat down slowly"), clip("c", "cat dog")]
    plan = build_plan(["the", "cat", "sat", "down", "fast"], pool, np.random.default_rng(0))
    assert plan[0]["tokens"] == ["the", "cat"]
    assert plan[1]["tokens"] == ["sat", "down"]
    assert plan[2] == {"missing": "fast"}


def test_unverified_words_are_not_used():
    pool = [clip("a", "the cat", ok=[True, False])]
    plan = build_plan(["the", "cat"], pool, np.random.default_rng(0))
    assert plan == [{"clip_id": "a", "path": "a.wav", "start": 0.0, "end": 0.4, "tokens": ["the"], "n_candidates": 1}, {"missing": "cat"}]


def test_splice_length_and_level():
    a, b = np.full(1600, 0.1, np.float32), np.full(1600, 0.4, np.float32)
    y = splice([a, b])
    assert len(y) == 3200 - int(0.03 * 16000)
    assert abs(np.sqrt(np.mean(y[:800] ** 2)) - np.sqrt(np.mean(y[-800:] ** 2))) < 1e-3
