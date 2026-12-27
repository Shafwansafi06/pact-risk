"""E117 decoder on synthetic probabilities: no dataset, no cache, no model calls."""
import itertools

import numpy as np

from pact import crossfusion_e117 as E


def test_emf_never_scores_below_argmax_and_is_near_the_exhaustive_optimum():
    rng = np.random.default_rng(0)
    gaps = []
    for _ in range(15):
        p = rng.dirichlet([1.5, .3, .4], 7)
        best = max(E.expected_macro_f1(p, np.array(y)) for y in itertools.product(range(3), repeat=7))
        got = E.expected_macro_f1(p, E.emf(p))
        assert got >= E.expected_macro_f1(p, p.argmax(1)) - 1e-12
        gaps.append(best - got)
    assert np.mean(gaps) < 0.03


def test_emf_keeps_confident_predictions_and_ignores_unsupported_classes():
    p = np.repeat(np.array([[.98, .02, 0.], [.02, .98, 0.]]), 20, 0)
    assert (E.emf(p) == p.argmax(1)).all()


def test_policy_probs_sum_state_mass():
    ps = np.array([[.2, .3, .5]])
    out = E.policy_probs(ps, np.array([0, 0, 2]))
    assert np.allclose(out[0, :3], [.5, 0, .5]) and np.isclose(out.sum(), 1)


def test_flip_scores_match_recomputation():
    rng = np.random.default_rng(1)
    p = rng.dirichlet([1, 1, 1, 1], 12)
    y = p.argmax(1)
    fl = E._flip_scores(p, y)
    for i in range(12):
        for k in range(4):
            z = y.copy()
            z[i] = k
            assert np.isclose(fl[i, k], E.expected_macro_f1(p, z))
