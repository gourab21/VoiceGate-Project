"""Response latency: time from the end of the challenge prompt to the start of the reply (seconds).

Genuine replies in the corpus protocol have no real latency, so it is sampled from a log-normal. THE PARAMETERS ARE AN
ASSUMPTION (median 1.0 s, sigma 0.35), not a measurement and not from the literature. Every result with
the latency feature is also reported without it, and with the parameters varied. The live study (E9) replaces them.
"""

import numpy as np

GENUINE_MEDIAN_S = 1.0
GENUINE_SIGMA = 0.35


def genuine_latency(rng: np.random.Generator, median: float = GENUINE_MEDIAN_S, sigma: float = GENUINE_SIGMA) -> float:
    return float(rng.lognormal(np.log(median), sigma))


def attacker_latency(synth_s: float, asr_s: float, extra_s: float = 0.0) -> float:
    """Offline-prepared clones cannot know the challenge, so the attacker has to transcribe it and synthesise the reply."""
    return float(asr_s + synth_s + extra_s)
