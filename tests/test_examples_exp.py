from pact import examples_exp as X
from pact.data import Example
from pact.pilot import sample_items


def ex(i, g, sev=3, doms=("Operational / Service",)):
    return Example(i, f"Step 1. [ACTION]: do {i} {'x' * (9000 if i == 'long' else 1)}", "", sev, list(doms), ["Execution / Action Hazard"], g)


def test_neighbours_exclude_own_group_and_cap_length():
    bank = [ex("a", "G1"), ex("b", "G1"), ex("long", "G2"), ex("c", "G3")]
    nb = X.neighbours([bank[0]], bank)[0]
    assert {b.example_id for b in nb} == {"long", "c"}
    job = X.examples_job(bank[0], nb, 1)
    assert "[earlier steps omitted]" in job[2] and len(job[2]) < 3000


def test_prompts_are_policy_blind_and_hide_the_item_labels():
    e = ex("z", "G9", 5, ("Financial / Assets",))
    _, system, user, _, tag = X.examples_job(e, [ex("c", "G3")], 2)
    for w in ("policy", "intervention", "approval", "abstain", "seek information"):
        assert w not in (system + user).lower()
    assert "Financial" not in user and 'severity="5"' not in user
    assert tag.endswith("-r2")


def test_repetitions_are_distinct_calls_and_run_one_reuses_e105():
    e = sample_items(150)[0]
    from pact import boundary as B
    assert X.facts_job(e, 1) == B.facts_job(e)
    f2 = X.facts_job(e, 2)
    assert f2[1:4] == B.facts_job(e)[1:4] and f2[4] != B.facts_job(e)[4]
    assert X.examples_job(e, [], 1)[4] != X.examples_job(e, [], 2)[4]


def test_bank_is_exploration_groups_only():
    groups = {e.scenario_group for e in sample_items(150)}
    bank = X.bank_items()
    assert len(bank) == 198 and {e.scenario_group for e in bank} == groups
