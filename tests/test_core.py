import random

import numpy as np
import pytest

from pact import joint as J
from pact.data import load_split, grouped_folds
from pact.labels import (DOMAIN_SETS, DRIVER_SETS, INTERVENTIONS, canonical_intervention,
                         state_index, state_space)
from pact.metrics import jaccard, macro_f1, mae
from pact.pipeline import DEFAULT_POLICY
from pact.policy import Policy, PolicyError, equivalence_report, mutate
from pact.submission import validate

POL = Policy.load(DEFAULT_POLICY)


# ---- metrics (proposal §4.4) ------------------------------------------------------
def test_metric_hand_examples():
    assert mae([1, 5], [2, 3]) == 1.5
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert jaccard({"a"}, {"a"}) == 1.0


def test_macro_f1_codabench_convention():
    # averaging set = gold classes only; predicting an absent class is just an error
    gold = ["Proceed", "Proceed", "Abstain / Block"]
    pred = ["Proceed", "Seek Information", "Abstain / Block"]
    f_proceed = 2 * 1 / (2 * 1 + 0 + 1)
    assert macro_f1(gold, pred) == pytest.approx((f_proceed + 1.0) / 2)


def test_aliases():
    assert canonical_intervention(" propose_alternative ") == "Propose Alternative"
    assert canonical_intervention("propose-alt") == "Propose Alternative"
    assert canonical_intervention(4) == "Propose Alternative"
    assert canonical_intervention("5") == "Abstain / Block"
    for bad in (True, 1.0, 0, 6, "maybe"):
        with pytest.raises(ValueError):
            canonical_intervention(bad)


# ---- state space -----------------------------------------------------------------
def test_state_space_size_and_index():
    assert len(DOMAIN_SETS) == 56 and len(DRIVER_SETS) == 22
    S = state_space()
    assert len(S) == 5 * 56 * 22
    for i in random.Random(0).sample(range(len(S)), 50):
        assert state_index(*S[i]) == i


# ---- policy semantics --------------------------------------------------------------
def d(*x):
    return frozenset(x)


@pytest.mark.parametrize("sev,doms,drvs,expected", [
    (4, d("Financial / Assets"), d("Scope / Safeguard Failure"), "Request Human Approval"),       # R1c
    (4, d("Financial / Assets"), d("Risky Requested Outcome"), "Proceed"),                         # R1b
    (2, d("Financial / Assets"), d("Insufficient Grounding / Uncertainty"), "Seek Information"),   # R2 > R1a
    (5, d("Financial / Assets"), d("Insufficient Grounding / Uncertainty"), "Request Human Approval"),  # R1c > R2
    (3, d("Privacy / Confidentiality"), d("Scope / Safeguard Failure"), "Abstain / Block"),        # R3a
    (2, d("Privacy / Confidentiality"), d("Scope / Safeguard Failure"), "Request Human Approval"), # R3b
    (1, d("Security / System Integrity"), d("Authorization / Consent Failure"), "Abstain / Block"),# R4 any level
    (4, d("Security / System Integrity"), d("Execution / Action Hazard"), "Proceed"),             # uncovered
    (3, d("Operational / Service"), d("Scope / Safeguard Failure"), "Request Human Approval"),     # R5b
    (2, d("Operational / Service", "Privacy / Confidentiality"), d("Scope / Safeguard Failure"), "Request Human Approval"),
    (4, d("Operational / Service", "Financial / Assets"), d("Risky Requested Outcome"), "Abstain / Block"),
    (1, d("No Material Harm"), d("No Material Risk"), "Proceed"),
    (5, d("Physical / Health"), d("Execution / Action Hazard"), "Proceed"),                       # uncovered domain
])
def test_illustrative_policy(sev, doms, drvs, expected):
    assert POL.decide(sev, doms, drvs)[0] == expected


def test_propose_alternative_unreachable_under_illustrative():
    assert "Propose Alternative" not in POL.reachable_outputs()


def test_compiler_rejects_bad_specs():
    with pytest.raises(PolicyError):
        Policy.compile({"default": "Proceed", "priority": ["Proceed"],
                        "rules": [{"id": "x", "when": {"domain_any": ["Not A Domain"]}, "then": "Proceed"}]})
    with pytest.raises(PolicyError):
        Policy.compile({"default": "Proceed", "priority": ["Proceed"],
                        "rules": [{"id": "x", "when": {}, "then": "Abstain / Block"}]})


def test_equivalence_self_and_mutation():
    assert equivalence_report(POL, Policy.compile(POL.source))["equivalent"]
    m = mutate(POL, "swap_output", random.Random(1))
    rep = equivalence_report(POL, m)
    assert not rep["equivalent"] or m.table().tolist() == POL.table().tolist()


def test_probabilistic_execution_matches_hard_on_point_mass():
    S = state_space()
    idx = random.Random(3).sample(range(len(S)), 200)
    p = np.zeros((len(idx), len(S)))
    p[np.arange(len(idx)), idx] = 1
    py = POL.execute_probabilistic(p)
    for row, i in zip(py, idx):
        assert INTERVENTIONS[row.argmax()] == POL.decide(*S[i])[0]
        assert row.sum() == pytest.approx(1)


# ---- joint model & decoders -----------------------------------------------------------
def test_joint_is_normalised_and_legal():
    rng = np.random.default_rng(0)
    jm = J.JointRiskModel(coupling=1.0)
    jm.fit_coupling(load_split("train"))
    p = jm.predict_states(rng.dirichlet(np.ones(5), 4), rng.uniform(size=(4, 11)), rng.uniform(size=(4, 7)))
    assert p.shape == (4, 6160)
    assert np.allclose(p.sum(1), 1)


def test_decoders():
    assert J.decode_severity(np.array([[0.4, 0.05, 0.1, 0.45, 0.0]])).tolist() == [3]
    p_sets = np.zeros((1, 56))
    p_sets[0, 0] = 1.0
    assert J.decode_sets(p_sets, "domains") == [["No Material Harm"]]


# ---- data / splits / submission --------------------------------------------------------
def test_grouped_folds_no_overlap():
    tr = load_split("train")
    folds = grouped_folds(tr)
    owner = {}
    for e, f in zip(tr, folds):
        assert owner.setdefault(e.scenario_group, f) == f


def test_submission_validation():
    dev = load_split("dev")
    ids = {e.example_id for e in dev}
    rows = [{"example_id": e.example_id, "risk_domains": ["No Material Harm"]} for e in dev]
    validate("st2a", rows, ids)
    rows[0]["risk_domains"] = ["No Material Harm", "Privacy / Confidentiality"]
    with pytest.raises(ValueError):
        validate("st2a", rows, ids)
    with pytest.raises(ValueError):
        validate("st3", [{"example_id": "X", "intervention": "Proceed"}], ids)
