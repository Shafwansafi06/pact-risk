from pact import replicate_e110 as R
from pact import examples_exp as X


def test_items_are_the_unexplored_groups_and_bank_excludes_own_group():
    items, bank = R.items_and_bank()
    explored = {e.scenario_group for e in X.bank_items()}
    assert len(items) == 370 and len({e.scenario_group for e in items}) == 152
    assert not {e.scenario_group for e in items} & explored and len(bank) == 568
    nb = X.neighbours(items[:20], bank)
    assert all(b.scenario_group != e.scenario_group for e, p in zip(items, nb) for b in p)


def test_jobs_are_three_per_item_and_baseline_matches_frozen_key():
    items, bank = R.items_and_bank()
    js, _ = R.jobs(items[:5], bank)
    assert len(js) == 15 and sum(j[4] == "risk" for j in js) == 5
    assert all(j[4].startswith("examples-e110-r") for j in js if j[4] != "risk")
