import numpy as np
from pact import thresholds_e111 as T
from pact import boundary as B


def test_default_parameters_reproduce_the_frozen_decoder():
    rng = np.random.default_rng(0)
    ps = rng.dirichlet(np.ones(5), 6); pd = rng.uniform(0.01, 0.99, (6, 11)); pr = rng.uniform(0.01, 0.99, (6, 7))
    assert T.decode((ps, pd, pr)) == B.decode((ps, pd, pr))
    assert T.decode((ps, pd, pr), 0.5, np.zeros(11)) == B.decode((ps, pd, pr))


def test_folds_keep_scenario_groups_together():
    groups = [f"G{i // 3}" for i in range(60)]
    f = T.folds(groups, 0)
    assert all(len({f[i] for i in range(60) if groups[i] == g}) == 1 for g in set(groups))
    assert sorted(set(f.tolist())) == list(range(T.FOLDS))
