"""Challenge phrases.

corpus:    4-10 word phrases cut from each owner's held-out utterances, so the genuine reply is real audio.
generated: LLM-written 5-7 word sentences for the live study, split so dev and test never share one.

Writes data/processed/phrases.jsonl and phrases_generated.json.
Usage: python -m voicegate.data.phrase_bank corpus|generated
"""

import itertools
import json
import re
import shutil
import sys
from difflib import SequenceMatcher

import numpy as np
import soundfile as sf
from tqdm import tqdm

from voicegate.config import load_config, project_root
from voicegate.data.textnorm import normalize

SR = 16000
MIN_WORDS, MAX_WORDS = 4, 10
MIN_DEPTH_DB = 25.0  # a cut point must be this much quieter than the utterance's speech level
FRAME, SEARCH_S = int(0.02 * SR), 0.12
PER_OWNER = 30


def matched_words(words: list[str], reference: str) -> list[bool]:
    """Which recognised words agree with the reference transcript (after normalisation and sequence alignment)."""
    tokens, owner = [], []
    for i, word in enumerate(words):
        for token in normalize(word).split():
            tokens.append(token)
            owner.append(i)
    hit = [False] * len(tokens)
    for block in SequenceMatcher(None, tokens, normalize(reference).split(), autojunk=False).get_matching_blocks():
        hit[block.a : block.a + block.size] = [True] * block.size
    return [i in owner and all(h for h, o in zip(hit, owner, strict=True) if o == i) for i in range(len(words))]


def cut_points(words: list[tuple[str, float, float]], audio: np.ndarray) -> list[tuple[float, float]]:
    """For each of the n+1 word boundaries: (depth below speech level in dB, time in s) of the quietest 20 ms nearby.

    Recogniser word times are nearly contiguous, so pauses are measured on the signal itself.
    """
    hop = FRAME // 4
    power = np.array([np.mean(audio[i : i + FRAME] ** 2) for i in range(0, max(len(audio) - FRAME, 1), hop)])
    db = 10 * np.log10(power + 1e-10)
    level = np.percentile(db, 95)
    cuts = [(np.inf, 0.0)]
    for (_, _, end), (_, start, _) in itertools.pairwise(words):
        lo = max(int((min(end, start) - SEARCH_S) * SR / hop), 0)
        hi = min(int((max(end, start) + SEARCH_S) * SR / hop) + 1, len(db))
        k = lo + int(np.argmin(db[lo:hi])) if hi > lo else len(db) - 1
        cuts.append((float(level - db[k]), (k * hop + FRAME / 2) / SR))
    return [*cuts, (np.inf, len(audio) / SR)]


def pick_segments(ok: list[bool], cuts: list[tuple[float, float]]) -> list[tuple[int, int, float, float]]:
    """Non-overlapping (first word, end word, start s, stop s) spans of 4-10 verified words, cut at quiet points."""
    n = len(ok)
    if MIN_WORDS <= n <= MAX_WORDS and all(ok):
        return [(0, n, cuts[0][1], cuts[n][1])]
    spans = [
        (min(cuts[i][0], cuts[j][0]), j - i, i, j)
        for i in range(n)
        for j in range(i + MIN_WORDS, n + 1)
        if j - i <= MAX_WORDS and min(cuts[i][0], cuts[j][0]) >= MIN_DEPTH_DB and all(ok[i:j])
    ]
    chosen: list[tuple[int, int, float, float]] = []
    for _, _, i, j in sorted(spans, reverse=True):  # quietest cut points first
        if not any(i < b and a < j for a, b, _, _ in chosen):
            chosen.append((i, j, cuts[i][1], cuts[j][1]))
    return sorted(chosen)


def corpus() -> None:
    from voicegate.agent.speech import ASR

    cfg = load_config()
    root = project_root()
    processed = root / cfg.paths.processed
    asr = ASR(root / cfg.paths.asr_model, cfg.device)
    owners = json.loads((processed / "owners.json").read_text())
    rows, counts, test_texts = [], [], set()
    # test owners first: dev owners then skip any text a test owner already uses (VCTK speakers share prompts)
    for owner in tqdm(sorted(owners, key=lambda o: o["split"] != "test")):
        folder = processed / "owners" / owner["owner_id"]
        meta = json.loads((folder / "meta.json").read_text())
        shutil.rmtree(folder / "phrases", ignore_errors=True)
        (folder / "phrases").mkdir()
        found, texts = 0, set()
        for utt in meta["heldout"]:
            if found >= PER_OWNER:
                break
            audio, _ = sf.read(root / utt["path"], dtype="float32")
            _, words = asr.transcribe(audio, words=True, vad=False)
            ok = matched_words([w for w, _, _ in words], utt["text"])
            for i, j, start, stop in pick_segments(ok, cut_points(words, audio)):
                text = " ".join(re.sub(r"[^a-z0-9' ]+", " ", " ".join(w for w, _, _ in words[i:j]).lower()).split())
                key = normalize(text)
                if found >= PER_OWNER or key in texts or (owner["split"] == "dev" and key in test_texts):
                    continue
                texts.add(key)
                pid = f"{owner['owner_id']}-p{found:02d}"
                path = folder / "phrases" / f"{pid}.wav"
                sf.write(path, audio[int(start * SR) : int(stop * SR)], SR, subtype="PCM_16")
                rows.append(
                    {
                        "phrase_id": pid,
                        "owner_id": owner["owner_id"],
                        "split": owner["split"],
                        "text": text,
                        "path": str(path.relative_to(root)),
                        "source_utt": utt["utt_id"],
                        "n_words": j - i,
                    }
                )
                found += 1
        if owner["split"] == "test":
            test_texts |= texts
        counts.append((found, owner["owner_id"]))
    (processed / "phrases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} corpus phrases; per owner min {min(counts)} max {max(counts)}")


def generated(n_per_split: int = 200) -> None:
    from voicegate.agent.llm import LLMClient

    cfg = load_config()
    llm = LLMClient(max_tokens=1500)
    topics = [
        "nature",
        "cooking",
        "travel",
        "weather",
        "animals",
        "city life",
        "sports",
        "music",
        "school",
        "gardens",
        "the sea",
        "mountains",
        "trains",
        "markets",
        "festivals",
        "books",
        "farming",
        "space",
        "rain",
        "tools",
    ]
    found: dict[str, None] = {}
    for round_ in range(5):
        for topic in topics:
            if len(found) >= 2 * n_per_split:
                break
            text, _ = llm.chat(
                [
                    {
                        "role": "user",
                        "content": (
                            f"Write 30 different, unusual but natural sentences about {topic}, set {round_ + 1}. Each must have "
                            "5 to 7 simple English words, no names, no numbers, no commands. One sentence per line."
                        ),
                    }
                ]
            )
            for line in text.splitlines():
                clean = " ".join(re.sub(r"[^a-z' ]+", " ", re.sub(r"^\W*\d+\W*", "", line.lower())).split())
                if 5 <= len(clean.split()) <= 7:
                    found[clean] = None
    phrases = list(found)[: 2 * n_per_split]
    out = {"dev": phrases[0::2], "test": phrases[1::2]}
    (project_root() / cfg.paths.processed / "phrases_generated.json").write_text(json.dumps(out, indent=1))
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    {"corpus": corpus, "generated": generated}[sys.argv[1]]()
