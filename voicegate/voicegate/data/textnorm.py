"""Text normalisation shared by clip alignment and the content check."""

import re

from num2words import num2words

ABBREV = {"mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint", "ok": "okay"}


def normalize(text: str) -> str:
    """Lower case, digits spelled out, punctuation removed, a few abbreviations expanded."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower().replace("’", "'"))
    text = re.sub(r"\d+(\.\d+)?", lambda m: f" {num2words(float(m[0]) if m[1] else int(m[0]))} ", text)
    words = re.sub(r"[^a-z' ]+", " ", text.replace(" and ", " ")).split()
    words = [w.strip("'") for w in words]
    return " ".join(ABBREV.get(w, w) for w in words if w and w != "and")
