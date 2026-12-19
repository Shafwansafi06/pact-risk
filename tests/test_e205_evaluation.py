"""Small analytical fixtures; these are not model inference or dataset results."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from pact import e205_evaluation as E
from pact import e205_protocol as P
from pact import rare_verifier as RV
from pact.data import Example
from pact.estimators import llm as L
from pact.labels import DOMAINS, DRIVERS, INTERVENTIONS
from pact.pilot_analysis import parse_outputs
from pact.policy import Policy
from pact.verifier_eval import _hard


def probability_answer(item):
    return {
        "severity": {f"s{s}": float(s == item.risk_severity) for s in range(1, 6)},
        "domains": {L._key(d): float(d in item.risk_domains) for d in DOMAINS},
        "drivers": {L._key(d): float(d in item.risk_drivers) for d in DRIVERS},
        "evidence_steps": [1], "rationale": "Synthetic analytical fixture, not model inference.",
    }


def fixture():
    policy = Policy.load(Path(__file__).resolve().parents[1] / "policies/illustrative-v1.json")
    states = [
        (1, ["No Material Harm"], ["No Material Risk"]),
        (5, ["Financial / Assets"], ["Execution / Action Hazard"]),
        (1, ["Financial / Assets"], ["Insufficient Grounding / Uncertainty"]),
        (5, ["Privacy / Confidentiality"], ["Scope / Safeguard Failure"]),
        (3, ["Operational / Service"], ["Scope / Safeguard Failure"]),
    ]
    items = [Example(f"synthetic-{i}", "Synthetic text", "Synthetic action", *states[i % 5],
                     scenario_group=f"group-{i // 2}") for i in range(20)]
    wrong = Example("wrong", "Synthetic text", "Synthetic action", *states[1], scenario_group="wrong")
    base = [probability_answer(wrong) for _ in items]
    marg, _ = parse_outputs(base)
    p = P.fixed_model().predict_states(*marg)
    baseline = _hard(policy, p)
    labels = [INTERVENTIONS[i] for i in baseline]
    frozen = {"item_ids": [e.example_id for e in items], "predictions": {
        key: labels for key in ["claude-indep-hard", "claude-direct", "claude-joint-hard",
                                "claude-indep-prob+direct(w=.5)"]}}
    targets = P.policy_targets(policy)
    triggers = RV.trigger_score(policy.execute_probabilistic(p), baseline, targets["rare"])
    answers = {i: {**RV.gold_answer(e, targets), "evidence_steps": [1], "rationale": "Synthetic fixture"}
               for i, e in enumerate(items) if triggers[i] >= .02}
    local = {"synthetic": {"risk": [probability_answer(e) for e in items], "verify": answers}}
    return items, base, local, answers, frozen, policy, targets, triggers


def test_complete_analytical_evaluation_and_risk_metrics_match_displayed_predictions(monkeypatch):
    args = fixture()

    def prohibited(*args, **kwargs):
        raise AssertionError("the evaluator attempted label-based risk calibration or dataset loading")

    monkeypatch.setattr(E.J.JointRiskModel, "fit_coupling", prohibited)
    import pact.data
    monkeypatch.setattr(pact.data, "load_split", prohibited)
    report = E.evaluate(*args, bootstrap_n=40)
    assert report["configs"]["standalone:synthetic"]["macro_f1"] == 1.0
    assert report["risk"]["standalone:synthetic"]["st1_mae"] == 0
    assert report["risk"]["standalone:synthetic"]["st2a_jaccard"] == 1
    assert report["risk"]["standalone:synthetic"]["st2b_jaccard"] == 1
    assert report["selected"] == "standalone:synthetic"
    assert "direct:historical" not in report["risk"]
    assert report["arm_info"]["direct:historical"]["eligible_for_selection"] is False
    assert "self-verify-nested" not in report["selection_scores"]
    assert set(report["arm_info"]["xverify:synthetic"]["out_of_fold_predictions_by_seed"]) == {"7", "11", "13"}
    policy = args[5]
    for arm, risk in report["risk"].items():
        predictions = risk["predictions"]
        decoded = [INTERVENTIONS.index(policy.decide(s, d, r)[0]) for s, d, r in
                   zip(predictions["severity"], predictions["domains"], predictions["drivers"])]
        assert decoded == report["predictions"][arm], arm
    pooled = report["models"]["synthetic"]["standalone_vs_claude_first_pass"]["metrics"]["_pooled"]
    assert pooled["corrected"] == pooled["first_pass_errors"] > 0
    assert pooled["introduced"] == pooled["both_wrong"] == 0
    assert pooled["phi_error_corr"] is None  # the perfect fixture has zero error variance
    assert report["bootstrap_macro_f1_vs_symbolic"]["standalone:synthetic"]["seed"] == 2027
    json.dumps(report, allow_nan=False)  # machine-readable, finite metrics only


def test_missing_required_responses_stop_before_gold_is_accessed():
    args = list(fixture())

    class UnreadableLabels:
        def __init__(self, e):
            self.example_id, self.scenario_group = e.example_id, e.scenario_group

        @property
        def risk_severity(self):
            raise AssertionError("gold was read before complete model response coverage")

    args[0] = [UnreadableLabels(e) for e in args[0]]
    broken = copy.deepcopy(args[2])
    broken["synthetic"]["verify"].pop(next(iter(broken["synthetic"]["verify"])))
    args[2] = broken
    with pytest.raises(P.ProtocolError, match="coverage"):
        E.evaluate(*args, bootstrap_n=40)


def test_trigger_or_baseline_mutations_are_rejected_before_scoring():
    args = list(fixture())
    changed = np.array(args[-1], copy=True)
    changed[0] = 0
    with pytest.raises(P.ProtocolError, match="trigger"):
        E.evaluate(*args[:-1], changed, bootstrap_n=40)
    frozen = copy.deepcopy(args[4])
    frozen["predictions"]["claude-indep-hard"][0] = "Proceed"
    args[4] = frozen
    with pytest.raises(P.ProtocolError, match="frozen baseline"):
        E.evaluate(*args, bootstrap_n=40)
