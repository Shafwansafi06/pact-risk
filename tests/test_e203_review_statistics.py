"""Synthetic checks for the offline PR #9 statistics."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "review_statistics", Path(__file__).resolve().parents[1] / "scripts/e203_review_statistics.py"
)
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def test_group_bootstrap_pairs_seeds_and_handles_absent_classes():
    gold = np.array([0, 0, 1, 1])
    baseline = np.zeros(4, dtype=int)
    groups = ["low", "low", "high", "high"]
    result = stats.paired_interval(gold, [baseline, baseline], [gold, baseline],
                                   groups, ["low", "high"], draws=500)
    assert result["point"] == pytest.approx(1 / 3)
    assert result["ci95"] == pytest.approx([0, .5])
    assert all(0 < count < 250 for count in result["absent_gold_draws"].values())


def test_confusion_rows_are_gold_and_under_intervention_is_directional():
    result = stats.metrics(np.array([0, 1, 2, 2]), np.array([1, 0, 1, 2]), ["a", "b", "c"])
    assert result["confusion"] == [[0, 1, 0], [1, 0, 0], [0, 1, 1]]
    assert (result["accuracy"], result["under"], result["over"]) == (.25, .5, .25)
    assert result["per_class"]["c"] == {"precision": 1, "recall": .5, "f1": 2 / 3, "support": 2}


def test_group_boundary_check_rejects_outer_leakage():
    with pytest.raises(AssertionError):
        stats.check_folds(np.array([0, 1]), [], np.array(["same", "same"]), "fold")
