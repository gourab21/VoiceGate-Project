import math

from voicegate.attacks.quality import wer


def test_wer_normalised():
    assert wer("Please transfer 5000 rupees to Rahul.", "please transfer five thousand rupees to rahul") == 0.0
    assert math.isclose(wer("unlock the front door", "unlock the back door"), 0.25)
