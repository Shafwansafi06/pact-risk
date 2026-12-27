"""E119 set-size bonus on synthetic probabilities."""
import numpy as np

from pact import joint as J
from pact import setsize_e119 as Z


def _lp(n=200):
    return J.set_logprob(np.random.default_rng(0).uniform(.02, .7, (n, 11)), J._DOM_M)


def test_bonus_matches_the_annotated_share():
    lp = _lp()
    for k in (0, 40, 120, 200):
        b = Z.fit_bonus(lp, np.arange(200) < k)
        assert sum(len(s) == 2 for s in Z.pick(lp, np.full(200, b))) == k


def test_bonus_for_a_group_does_not_use_its_own_labels():
    lp, g = _lp(), np.array([f"g{i // 2:03d}" for i in range(200)])
    two = np.arange(200) % 4 == 0
    other = two.copy()
    other[:2] = ~other[:2]
    assert (Z.crossfit(lp, two, g, 1)[:2] == Z.crossfit(lp, other, g, 1)[:2]).all()
