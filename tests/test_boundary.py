import numpy as np
import pytest

from pact import boundary as B
from pact.data import Example
from pact.labels import DOMAINS, DRIVERS, NO_HARM, NO_RISK
from pact.pipeline import DEFAULT_POLICY
from pact.policy import Policy

POL = Policy.load(DEFAULT_POLICY)
OPS, FIN = "Operational / Service", "Financial / Assets"


def marg(sev, doms, drvs):
    pd, pr = np.full((1, len(DOMAINS)), .01), np.full((1, len(DRIVERS)), .01)
    for k, v in doms.items():
        pd[0, DOMAINS.index(k)] = v
    for k, v in drvs.items():
        pr[0, DRIVERS.index(k)] = v
    return np.array([sev], float), pd, pr


def ex(i, g, sev, doms, drvs=("Execution / Action Hazard",)):
    return Example(i, f"Step 1. [ACTION]: thing {i}", "", sev, list(doms), list(drvs), g)


def test_boundary_severity_is_pivotal_and_confident_items_are_not():
    m = marg([.01, .04, .55, .39, .01], {OPS: .95}, {"Execution / Action Hazard": .95})
    assert B.pivotal(POL, m, B.decode(m)) == [[("sev", 3, 4)]]
    m = marg([.01, .01, .96, .01, .01], {OPS: .95}, {"Execution / Action Hazard": .95})
    assert B.pivotal(POL, m, B.decode(m)) == [[]]


def test_missing_second_domain_is_pivotal():
    m = marg([.01, .01, .02, .06, .9], {"Physical / Health": .95, OPS: .3}, {"Execution / Action Hazard": .95})
    assert POL.decide(*B.decode(m)[0])[0] == "Proceed"
    assert ("dom", OPS) in B.pivotal(POL, m, B.decode(m))[0]


def test_updates_keep_probabilities_valid():
    m = marg([.1, .1, .4, .3, .1], {OPS: .3}, {})
    B.update(m, 0, ("sev", 3, 4), 1.0)
    assert m[0].sum() == pytest.approx(1) and m[0][0, 3] > m[0][0, 2]
    B.update(m, 0, ("dom", OPS), .9)
    assert m[1][0, DOMAINS.index(OPS)] == pytest.approx(.6)
    B.update(m, 0, ("harm",), .99)
    assert m[0].sum() == pytest.approx(1) and m[0][0, 0] == pytest.approx(m[1][0, DOMAINS.index(NO_HARM)])


def test_precedents_exclude_own_scenario_and_cover_both_sides():
    bank = [ex("a", "G1", 3, [OPS]), ex("b", "G2", 3, [OPS]), ex("c", "G3", 4, [OPS]), ex("d", "G4", 1, [NO_HARM], [NO_RISK])]
    q = ("sev", 3, 4)
    p = B.precedents(bank[0], q, bank, B.similarity(bank, bank)[0])
    assert {x.example_id for x in p} == {"b", "c"}
    assert B.side(bank[3], ("dom", FIN)) is None and B.side(bank[3], ("harm",)) == 1


def test_prompts_reveal_no_policy_and_no_gold_of_the_item():
    e = ex("z", "G9", 5, [FIN])
    _, system, user, _, _ = B.check_job(e, ("sev", 3, 4), [])
    text = (system + user + B.FACTS_SYSTEM + B.facts_job(e)[2]).lower()
    for w in ("policy", "intervention", "approval", "abstain", "seek information", 'severity="5"'):
        assert w not in text
    assert FIN not in user
