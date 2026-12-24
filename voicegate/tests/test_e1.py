import math

from voicegate.eval.e1 import aggregate, markdown


def test_aggregate_mean_std():
    rows = [
        {"group": "G", "metrics": {"a_dev": {"eer": e, "min_dcf": d}}} for e, d in ((2.0, 0.1), (4.0, 0.3), (6.0, 0.2))
    ]
    table = aggregate(rows, ["a_dev", "a_eval"])
    entry = table["G"]["a_dev"]
    assert entry["n"] == 3 and math.isclose(entry["eer"]["mean"], 4.0) and math.isclose(entry["eer"]["std"], 2.0)
    assert "a_eval" not in table["G"]
    assert "4.00 ± 2.00" in markdown(table, ["a_dev", "a_eval"])


def test_single_model_has_no_std():
    table = aggregate([{"group": "P", "metrics": {"s": {"eer": 36.0, "min_dcf": 0.8}}}], ["s"])
    assert table["P"]["s"]["eer"]["std"] is None
    assert "36.00 |" in markdown(table, ["s"])
