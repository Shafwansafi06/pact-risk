"""E007 cross-model harness: predicate statistics, selection freeze and protocol guards (no network)."""

import numpy as np

from pact import crossmodel as X


def test_predicate_report_counts_and_correlation():
    gold = np.array([[0, 1], [1, 0], [2, 1], [0, 0]])
    ref = np.array([[0, 1], [0, 0], [1, 1], [0, 1]])     # wrong on rows 1,2 (col0) and row 3 (col1)
    oth = np.array([[0, 1], [1, 0], [1, 1], [0, 1]])     # fixes row 1, shares rows 2 and 3
    r = X.predicate_report(gold, ref, oth, ["band", "d"])
    assert r["band"]["disagree"] == 1 and r["band"]["other_right_when_disagree"] == 1
    assert r["band"]["p_other_wrong_given_ref_wrong"] == 0.5 and r["band"]["both_wrong"] == 1
    assert r["d"]["both_wrong"] == 1 and r["d"]["disagree"] == 0
    assert np.isclose(r["_pooled"]["acc_ref"], 5 / 8) and np.isclose(r["_pooled"]["acc_other"], 6 / 8)


def test_nested_picks_fewer_verifications_on_ties():
    gold = np.array([0, 1, 0, 1] * 10)
    base = np.zeros(40, int)
    perfect = gold.copy()
    out, picks = X._nested(gold, base, {(0.02, 1.0): perfect, (0.5, 1.0): perfect}, seed=7)
    assert all(p == (0.5, 1.0) for p in picks) and (out == gold).all()
