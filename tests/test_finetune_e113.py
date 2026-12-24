import json

import numpy as np
import pytest

from pact import finetune_e113 as F
from pact.data import load_split
from pact.labels import DOMAINS, DRIVERS


def row(p):
    return {"severity": [.1, .1, .6, .1, .1]} | {f"dom{j}": [1 - p, p] for j in range(len(DOMAINS))} | {f"drv{j}": [1 - p, p] for j in range(len(DRIVERS))}


def test_folds_never_split_a_group():
    tr, f = load_split("train"), F.record()["folds"]
    fold = {}
    for e, k in zip(tr, f):
        assert fold.setdefault(e.scenario_group, k) == k
    assert set(f) == set(range(5))


def test_probabilities_use_the_true_option_and_average():
    a, b = F.from_probs([row(.8)]), F.from_probs([row(.2)])
    assert np.allclose(a[1], .8) and np.allclose(a[2], .8) and a[0].argmax() == 2
    assert np.allclose(F.average([a, b])[1], .5)


def test_incomplete_or_duplicate_predictions_are_rejected(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps({"key": "a", "probs": row(.5)}) + "\n")
    with pytest.raises(SystemExit):
        F.load_preds([p], ["a", "b"])
    with pytest.raises(SystemExit):
        F.load_preds([p, p], ["a"])
