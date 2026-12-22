from pact import decision as D
from pact.metrics import group_bootstrap_diff
import numpy as np


def test_grouped_bootstrap_differs_from_item_bootstrap_when_groups_have_siblings():
    rng = np.random.default_rng(0)
    groups = [f"G{i // 2}" for i in range(80)]  # 40 groups of two siblings
    gold = rng.integers(0, 4, 80)
    a = np.where(rng.random(80) < 0.8, gold, (gold + 1) % 4)
    a[1::2] = np.where(a[0::2] == gold[0::2], gold[1::2], (gold[1::2] + 1) % 4)  # siblings err together
    b = np.where(rng.random(80) < 0.6, gold, (gold + 1) % 4)
    f = lambda i: D.f1_idx(gold[i], a[i]) - D.f1_idx(gold[i], b[i])
    by_group, by_item = group_bootstrap_diff(groups, f, n=500), group_bootstrap_diff([str(i) for i in range(80)], f, n=500)
    assert by_group[0] == by_item[0] and by_group[1:] != by_item[1:]


def test_corrected_analysis_resamples_scenario_groups():
    import inspect
    from pact import analyse_e110
    src = inspect.getsource(analyse_e110.main)
    assert "groups = [e.scenario_group for e in items]" in src and "contrasts(groups," in src
