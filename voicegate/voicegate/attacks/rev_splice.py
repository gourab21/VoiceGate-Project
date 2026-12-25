"""Splicing attacker (R7): build a reply to a challenge phrase from real recordings of the owner, without a cloning model.

Pure functions, no models:
  contains_seq(tokens, seq)       does `seq` occur as a contiguous word sequence in `tokens`
  pool_for_phrase(...)            EXCLUSION RULE: drop the phrase's source utterance and every clip that contains the phrase
  build_plan(target, pool, rng)   longest matching word runs first, then single words; missing words are reported
  splice(pieces, sr)              loudness matching between pieces + the 30 ms linear cross-fade of attacks/adaptive.py
A clip is {"clip_id", "path", "ref_norm" (normalised reference transcript), "words": [{"tok", "start", "end", "ok"}]}, where
`ok` says the recognised word matched the reference transcript (data/phrase_bank.matched_words).
"""

import numpy as np

SR = 16000
FADE_S = 0.03  # attacks/adaptive.concat_words uses a 30 ms linear cross-fade


def contains_seq(tokens: list[str], seq: list[str]) -> bool:
    n, m = len(tokens), len(seq)
    if m == 0 or m > n:
        return False
    return any(tokens[i : i + m] == seq for i in range(n - m + 1))


def pool_for_phrase(phrase_tokens: list[str], source_utt: str, clips: list[dict]) -> tuple[list[dict], list[str]]:
    """Clips the attacker may use for this phrase, and the ids that were excluded.

    Excluded: the phrase's source utterance, and any clip whose reference transcript or recognised words contain the phrase
    as a contiguous word sequence (otherwise the attacker would simply play the true answer)."""
    keep, dropped = [], []
    for c in clips:
        rec = [w["tok"] for w in c["words"] if w["tok"]]
        rec = [t for w in rec for t in w.split()]
        if c["clip_id"] == source_utt or contains_seq(c["ref_norm"].split(), phrase_tokens) or contains_seq(rec, phrase_tokens):
            dropped.append(c["clip_id"])
        else:
            keep.append(c)
    return keep, dropped


def _runs(pool: list[dict]):
    """Every run of consecutive verified words in the pool: (clip index, first word, last word + 1, tokens)."""
    for ci, c in enumerate(pool):
        w = c["words"]
        for i in range(len(w)):
            toks = []
            for j in range(i, len(w)):
                if not w[j]["ok"] or not w[j]["tok"]:
                    break
                toks += w[j]["tok"].split()
                yield ci, i, j + 1, tuple(toks)


def index_runs(pool: list[dict], max_len: int = 12) -> dict:
    idx: dict[tuple, list] = {}
    for ci, i, j, toks in _runs(pool):
        if len(toks) <= max_len:
            idx.setdefault(toks, []).append((ci, i, j))
    return idx


def build_plan(target: list[str], pool: list[dict], rng: np.random.Generator, idx: "dict | None" = None) -> list[dict]:
    """Greedy left to right: at each position take the longest run of the pool that matches the next target words.

    Among all occurrences of that run one is drawn at random (n_candidates is recorded, so single words keep at least two
    candidates when the pool has them). A target word with no occurrence is returned as {"missing": word}."""
    idx = idx if idx is not None else index_runs(pool, max_len=len(target))
    plan, p = [], 0
    while p < len(target):
        for L in range(len(target) - p, 0, -1):
            cands = idx.get(tuple(target[p : p + L]))
            if cands:
                ci, i, j = cands[int(rng.integers(len(cands)))]
                c = pool[ci]
                plan.append({"clip_id": c["clip_id"], "path": c["path"], "start": c["words"][i]["start"], "end": c["words"][j - 1]["end"],
                             "tokens": list(target[p : p + L]), "n_candidates": len(cands)})
                p += L
                break
        else:
            plan.append({"missing": target[p]})
            p += 1
    return plan


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if len(x) else 0.0


def splice(pieces: list[np.ndarray], sr: int = SR) -> np.ndarray:
    """Match every piece to the median RMS of the pieces, then join with the 30 ms linear cross-fade of adaptive.concat_words."""
    pieces = [p.astype(np.float32) for p in pieces if len(p)]
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    target = float(np.median([rms(p) for p in pieces]))
    pieces = [p * (target / rms(p)) if rms(p) > 0 else p for p in pieces]
    fade = int(FADE_S * sr)
    y = pieces[0]
    for q in pieces[1:]:
        k = min(fade, len(y), len(q))
        if k == 0:
            y = np.concatenate([y, q])
            continue
        ramp = np.linspace(0, 1, k, dtype=np.float32)
        y = np.concatenate([y[:-k], y[-k:] * (1 - ramp) + q[:k] * ramp, q[k:]])
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def trim(x: np.ndarray, sr: int = SR, top_db: float = 35.0) -> np.ndarray:
    """Remove leading and trailing frames more than top_db below the peak frame (20 ms frames)."""
    f = int(0.02 * sr)
    if len(x) < f:
        return x
    e = np.array([np.mean(x[i : i + f] ** 2) for i in range(0, len(x) - f + 1, f)]) + 1e-12
    db = 10 * np.log10(e / e.max())
    on = np.where(db > -top_db)[0]
    return x[on[0] * f : (on[-1] + 1) * f] if len(on) else x
