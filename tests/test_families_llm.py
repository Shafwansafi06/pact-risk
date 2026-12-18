import pytest

from pact.data import load_split
from pact.families_llm import make_policies
from pact.pipeline import DEFAULT_POLICY, silver_st3
from pact.policy import Policy, equivalence_report


def test_policies_are_new_deterministic_and_train_only():
    try:
        items = load_split("train")[:150]
    except FileNotFoundError:
        pytest.skip("data not fetched")
    base = Policy.load(DEFAULT_POLICY)
    a = make_policies(base, items, n_per_kind=2)
    b = make_policies(base, items, n_per_kind=2)
    assert [p.source for _, p, _ in a] == [p.source for _, p, _ in b]
    g0 = silver_st3(base, items)
    for _, p, n_dis in a:
        assert not equivalence_report(base, p)["equivalent"] and n_dis > 0
        assert silver_st3(p, items) != g0
