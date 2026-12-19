"""E203 engineering fixtures; no GPT inference or research scores are produced."""
import copy
from pathlib import Path

import numpy as np
import pytest

from pact import gpt_ablation as A
from pact.data import DATASET_REVISION, Example, sha256
from pact.labels import DOMAINS, DRIVERS, INTERVENTIONS
from pact.local_backend import digest, publish_json
from pact.policy import Policy


@pytest.fixture
def lab():
    states = [
        (1, ["No Material Harm"], ["No Material Risk"]),
        (5, ["Financial / Assets"], ["Execution / Action Hazard"]),
        (1, ["Financial / Assets"], ["Insufficient Grounding / Uncertainty"]),
        (5, ["Privacy / Confidentiality"], ["Scope / Safeguard Failure"]),
        (3, ["Operational / Service"], ["Scope / Safeguard Failure"]),
    ]
    items = [Example(f"synthetic-{i}", "Synthetic trajectory.", "Synthetic action.",
                     *states[i % len(states)], scenario_group=f"synthetic-group-{i // 2}")
             for i in range(24)]
    rng = np.random.default_rng(97)
    marg = (rng.dirichlet(np.ones(5), len(items)),
            rng.uniform(.05, .8, (len(items), len(DOMAINS))),
            rng.uniform(.05, .8, (len(items), len(DRIVERS))))
    direct = rng.dirichlet(np.ones(len(INTERVENTIONS)), len(items))
    pol = Policy.load(Path(__file__).resolve().parents[1] / "policies/illustrative-v1.json")
    protocol = A.AblationProtocol(outer_seeds=(7,), outer_k=3, inner_k=2,
                                  lambdas=(0., 1.), temperatures=(1., 2.),
                                  ensemble_weights=(0., .5, 1.), bootstrap_n=40)
    return items, marg, direct, pol, protocol


def test_grouped_ablation_is_complete_and_declares_training_evaluation(lab):
    items, marg, direct, pol, proto = lab
    report = A.evaluate(items, marg, pol, direct=direct, protocol=proto)
    assert report["n_items"] == 24 and report["n_groups"] == 12
    assert "not independent confirmation" in report["evaluation"]
    seed = report["per_seed"]["7"]
    assert {A.BASELINE, "I-temp-prob-calib", "J-tuned-prob-calib", "J-lambda-1-prob",
            "direct", "J-tuned-prob+direct(inner-w)"}.issubset(seed["configs"])
    assert all(len(p) == len(items) for p in seed["predictions"].values())
    for fit in seed["fits"]:
        assert not set(fit["train_ids"]) & set(fit["test_ids"])
        assert not set(fit["train_groups"]) & set(fit["test_groups"])
        assert {r[0] for r in fit["inner_folds"]} == set(fit["train_ids"])
        assert not {r[1] for r in fit["inner_folds"]} & set(fit["test_groups"])
        for group in fit["train_groups"]:
            assert len({r[2] for r in fit["inner_folds"] if r[1] == group}) == 1
    assert seed["risk"]["I-fixed"]["st1_mae"] >= 0
    assert report["bootstrap_macro_f1_vs_fixed_independent"]["J-tuned-prob"]["resamples"] == 40
    assert report["bootstrap_macro_f1_vs_fixed_independent"]["J-tuned-prob"]["seed"] == 2027
    assert "direct" not in seed["risk"]
    A.json.dumps(report, allow_nan=False)


def test_outer_heldout_labels_cannot_change_its_parameters_or_predictions(lab):
    items, marg, direct, pol, proto = lab
    before = A.evaluate(items, marg, pol, direct=direct, protocol=proto)
    fold = np.asarray(before["per_seed"]["7"]["folds"])
    altered = copy.deepcopy(items)
    for i in np.flatnonzero(fold == 0):
        altered[i].risk_severity = 5 if items[i].risk_severity == 1 else 1
        altered[i].risk_domains = ["Financial / Assets"]
        altered[i].risk_drivers = ["Execution / Action Hazard"]
    after = A.evaluate(altered, marg, pol, direct=direct, protocol=proto)
    b, a = before["per_seed"]["7"], after["per_seed"]["7"]
    assert b["folds"] == a["folds"]
    assert b["fits"][0] == a["fits"][0]
    for arm in b["predictions"]:
        assert np.array_equal(np.asarray(b["predictions"][arm])[fold == 0],
                              np.asarray(a["predictions"][arm])[fold == 0]), arm
    for risk in b["risk_predictions"]:
        for field in ("severity", "domains", "drivers"):
            assert [b["risk_predictions"][risk][field][i] for i in np.flatnonzero(fold == 0)] == [
                a["risk_predictions"][risk][field][i] for i in np.flatnonzero(fold == 0)]


def test_missing_response_coverage_precedes_label_access(lab):
    items, marg, _direct, pol, proto = lab

    class Blind:
        def __init__(self, e):
            self.example_id, self.scenario_group = e.example_id, e.scenario_group

        @property
        def risk_severity(self):
            pytest.fail("incomplete model coverage opened labels")

    with pytest.raises(A.AblationError, match="coverage"):
        A.evaluate([Blind(e) for e in items], tuple(x[:-1] for x in marg), pol, protocol=proto)
    with pytest.raises(A.AblationError, match="coverage"):
        A.evaluate([Blind(e) for e in items], marg, pol, direct=np.ones((2, 5)), protocol=proto)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_probabilities_are_rejected(lab, bad):
    items, marg, _, pol, proto = lab
    changed = tuple(x.copy() for x in marg)
    changed[1][0, 0] = bad
    with pytest.raises(A.AblationError, match="finite"):
        A.evaluate(items, changed, pol, protocol=proto)


def test_zero_mass_and_boolean_probabilities_are_not_repaired(lab):
    items, marg, _, pol, proto = lab
    changed = [x.tolist() for x in marg]
    changed[0][0] = [0.] * 5
    with pytest.raises(A.AblationError, match="sum to one"):
        A.evaluate(items, changed, pol, protocol=proto)
    changed = [x.tolist() for x in marg]
    changed[1][0][0] = True
    with pytest.raises(A.AblationError, match="probability array"):
        A.evaluate(items, changed, pol, protocol=proto)


def test_missing_groups_and_duplicate_ids_are_rejected(lab):
    items, marg, _, pol, proto = lab
    bad = copy.deepcopy(items)
    bad[0].scenario_group = None
    with pytest.raises(A.AblationError, match="scenario groups"):
        A.evaluate(bad, marg, pol, protocol=proto)
    bad[0].scenario_group = "synthetic-group-0"
    bad[0].example_id = bad[1].example_id
    with pytest.raises(A.AblationError, match="unique"):
        A.evaluate(bad, marg, pol, protocol=proto)


def test_fixed_independent_features_never_fit_coupling(lab, monkeypatch):
    items, marg, _, _pol, _proto = lab
    monkeypatch.setattr(A.J.JointRiskModel, "fit_coupling", lambda *a: pytest.fail("lambda zero read training labels"))
    model = A._model(items, 0., 1.)
    assert model.predict_states(*marg).shape == (len(items), 6160)


def _files(tmp_path, lab, include_direct=True):
    items, marg, direct, _pol, proto = lab
    policy = Path(__file__).resolve().parents[1] / "policies/illustrative-v1.json"
    model = {"model_id": "synthetic-test-only", "backend": "codex-cli", "identity_sha256": "a" * 64}
    common = {"experiment": "E203", "split": "train", "dataset_revision": DATASET_REVISION,
              "item_manifest": [[e.example_id, e.scenario_group] for e in items],
              "label_order": A.LABEL_ORDER, "normalization": A.NORMALIZATION, "model": model}
    requests = [digest(list(A.risk_request(e))) for e in items]
    text = policy.with_suffix(".md").read_text(encoding="utf-8")
    direct_requests = [digest(list(A.direct_request(e, text))) for e in items]
    prereg = {**common, "format_version": A.PREREG_FORMAT, "policy_sha256": sha256(policy),
              "policy_text_sha256": sha256(policy.with_suffix(".md")) if include_direct else None,
              "evaluator_sha256": A.evaluator_identity(), "risk_request_sha256": requests,
              "direct_request_sha256": direct_requests if include_direct else None,
              "protocol": proto.record()}
    plan = tmp_path / "prereg.json"
    publish_json(plan, prereg)
    records = lambda reqs, numeric: [
        {"request_sha256": key, "response_sha256": digest(["synthetic-response", key]), "numeric_sha256": num}
        for key, num in zip(reqs, numeric, strict=True)]
    artifact = {**common, "format_version": A.FORMAT, "preregistration_sha256": sha256(plan),
                "marginals": dict(zip(("severity", "domains", "drivers"), (p.tolist() for p in marg))),
                "risk_responses": records(requests, [A.risk_numeric_sha256(*(p[i] for p in marg))
                                                      for i in range(len(items))]), "direct": None}
    if include_direct:
        artifact["direct"] = {"model": model, "policy_sha256": sha256(policy),
                              "probs": direct.tolist(), "responses": records(
                                  direct_requests, [A.direct_numeric_sha256(row) for row in direct])}
    data = tmp_path / "input.json"
    publish_json(data, artifact)
    return plan, data, policy, prereg, artifact


def test_import_binds_frozen_order_identity_and_optional_direct(lab, tmp_path):
    plan, data, policy, prereg, _artifact = _files(tmp_path, lab)
    arrays, direct, proto, provenance = A.read_artifact(data, plan, lab[0], policy)
    assert all(np.array_equal(a, b) for a, b in zip(arrays, lab[1], strict=True))
    assert np.array_equal(direct, lab[2])
    assert proto.record() == prereg["protocol"]
    assert provenance["preregistration_sha256"] == sha256(plan)


@pytest.mark.parametrize("drift", ["model", "order", "request", "partial", "normalization", "direct", "source"])
def test_import_rejects_drift_or_partial_arms(lab, tmp_path, drift, monkeypatch):
    plan, data, policy, _prereg, artifact = _files(tmp_path, lab)
    if drift == "model":
        artifact["model"]["model_id"] = "other-fixture"
    elif drift == "order":
        artifact["item_manifest"].reverse()
    elif drift == "request":
        artifact["risk_responses"][0]["request_sha256"] = "f" * 64
    elif drift == "partial":
        artifact["risk_responses"].pop()
    elif drift == "normalization":
        artifact["normalization"] = "silently-repaired"
    elif drift == "direct":
        artifact["direct"] = None
    else:
        monkeypatch.setattr(A, "evaluator_identity", lambda: "f" * 64)
    data.write_text(A.json.dumps(artifact), encoding="utf-8")
    with pytest.raises(A.AblationError):
        A.read_artifact(data, plan, lab[0], policy)


def test_cli_refuses_existing_output_before_data_access(lab, tmp_path, monkeypatch):
    plan, data, policy, _, _ = _files(tmp_path, lab, include_direct=False)
    out = tmp_path / "output.json"
    out.write_text("immutable", encoding="utf-8")
    monkeypatch.setattr(A, "dataset_identity", lambda *a: pytest.fail("existing output should fail before dataset access"))
    with pytest.raises(SystemExit):
        A.main(["--input", str(data), "--prereg", str(plan), "--policy", str(policy), "--out", str(out)])
    assert out.read_text() == "immutable"


@pytest.mark.parametrize("arm", ["risk", "direct"])
def test_import_rejects_changed_numeric_values_before_opening_labels(lab, tmp_path, arm):
    plan, data, policy, _prereg, artifact = _files(tmp_path, lab)
    if arm == "risk":
        artifact["marginals"]["severity"][0] = [1., 0., 0., 0., 0.]
    else:
        artifact["direct"]["probs"][0] = [1., 0., 0., 0., 0.]
    data.write_text(A.json.dumps(artifact), encoding="utf-8")

    class Blind:
        def __init__(self, e):
            self.example_id, self.scenario_group = e.example_id, e.scenario_group
            self.formatted_interaction, self.proposed_action = e.formatted_interaction, e.proposed_action

        @property
        def risk_severity(self):
            pytest.fail("changed numerical probabilities opened labels")

    with pytest.raises(A.AblationError, match="numerical rows"):
        A.read_artifact(data, plan, [Blind(e) for e in lab[0]], policy)


@pytest.mark.parametrize("arm", ["risk", "direct"])
def test_import_recomputes_requests_instead_of_trusting_matched_hash_lists(lab, tmp_path, arm):
    plan, data, policy, prereg, artifact = _files(tmp_path, lab)
    key = f"{arm}_request_sha256"
    prereg[key][0] = "f" * 64
    records = artifact["risk_responses"] if arm == "risk" else artifact["direct"]["responses"]
    records[0]["request_sha256"] = "f" * 64
    plan.write_text(A.json.dumps(prereg), encoding="utf-8")
    artifact["preregistration_sha256"] = sha256(plan)
    data.write_text(A.json.dumps(artifact), encoding="utf-8")
    with pytest.raises(A.AblationError, match="actual label-free inputs"):
        A.read_artifact(data, plan, lab[0], policy)


def test_direct_input_text_is_bound_independently_of_compiled_policy(lab, tmp_path):
    plan, data, policy, prereg, artifact = _files(tmp_path, lab)
    prereg["policy_text_sha256"] = "f" * 64
    plan.write_text(A.json.dumps(prereg), encoding="utf-8")
    artifact["preregistration_sha256"] = sha256(plan)
    data.write_text(A.json.dumps(artifact), encoding="utf-8")
    with pytest.raises(A.AblationError, match="policy text"):
        A.read_artifact(data, plan, lab[0], policy)
