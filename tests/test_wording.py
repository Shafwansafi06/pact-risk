from collections import Counter

import numpy as np
import pytest

from pact import wording as W
from pact.formulations import formulations


def test_disagreement_separates_noise_from_wording():
    same = np.zeros((4, 5, 2), int)
    assert [x.mean() for x in W.disagreement(same)] == [0, 0]
    wording = same.copy()
    wording[:, 0, :] = 1  # one text always differs, repetitions agree
    w, b = W.disagreement(wording)
    assert w.mean() == 0 and b.mean() == pytest.approx(0.4)
    noise = np.random.default_rng(0).integers(0, 2, (20000, 5, 2))  # pure noise: no excess
    w, b = W.disagreement(noise)
    assert abs(b.mean() - w.mean()) < 0.01


def test_design_is_balanced_and_repetitions_send_identical_requests():
    items = W.select_items()
    assert len(items) == 75 == len({e.scenario_group for e in items})
    js = W.make_jobs(items, formulations())
    assert len(js) == 750 == len({j[0] for j in js})
    assert set(Counter(j[0].split("|")[1] for j in js).values()) == {150}
    a, b = [next(j for j in js if j[0] == f"{items[0].example_id}|F1-original|{r}") for r in (1, 2)]
    assert a[1:4] == b[1:4] and a[4] != b[4]


def test_calls_are_blocked_until_texts_are_validated(monkeypatch, tmp_path):
    monkeypatch.setattr(W, "PREREG", tmp_path / "none.json")
    with pytest.raises(SystemExit, match="validate"):
        W.main(["call", "--cap-usd", "0"])
