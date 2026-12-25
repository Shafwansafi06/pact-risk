import numpy as np

from pact import ensemble_e114 as E


def test_combine_is_symmetric_and_keeps_a_single_estimate():
    r = np.random.default_rng(0)
    ms = [(r.dirichlet(np.ones(5), 3), r.uniform(.01, .99, (3, 11)), r.uniform(.01, .99, (3, 7))) for _ in range(3)]
    for a, b in zip(E.combine(ms), E.combine(ms[::-1])):
        assert np.allclose(a, b)
    one = E.combine(ms[:1])
    assert np.allclose(one[1], ms[0][1]) and np.allclose(one[0].sum(1), 1)


def test_new_items_get_examples_only_from_other_groups():
    train, x, new = E.setup()
    assert len(train) == len(x) == 568 and len(new) == 48
    by = {}
    for e in train:
        by.setdefault(e.scenario_group, []).append(e)
    for e in train:
        if e.example_id in new:
            examples = x[e.example_id][0][2].split("</labelled_examples>")[0]
            for s in by[e.scenario_group]:
                assert s.formatted_interaction[:1500] not in examples
