"""Content check: does the spoken reply contain the challenge phrase? Score = 1 - normalised WER, clipped to [0, 1]."""

import jiwer

from voicegate.data.textnorm import normalize


def content_score(expected: str, heard: str) -> float:
    ref, hyp = normalize(expected), normalize(heard or "")
    if not ref:
        raise ValueError("empty expected phrase")
    if not hyp:
        return 0.0
    return float(min(1.0, max(0.0, 1.0 - jiwer.wer(ref, hyp))))
