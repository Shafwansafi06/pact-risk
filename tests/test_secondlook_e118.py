import numpy as np

from pact import secondlook_e118 as S
from pact.data import load_split


def test_examples_are_sixteen_distinct_cases_from_other_groups():
    tr = load_split("train")
    full, act = (S.similarity([getattr(e, k) for e in tr]) for k in ("formatted_interaction", "proposed_action"))
    assert np.allclose(np.diag(full), 1)
    for i in range(0, len(tr), 60):
        ex = S.examples(tr, i, full, act)
        assert len({b.example_id for b in ex}) == 2 * S.HALF
        assert all(b.scenario_group != tr[i].scenario_group for b in ex)
        assert S.job(tr[i], ex) == S.job(tr[i], S.examples(tr, i, full, act))
