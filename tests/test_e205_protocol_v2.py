"""Scientific integrity regressions for the isolated E206 protocol."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from pact import e206_protocol as P
from pact.data import Example
from pact.joint import JointRiskModel
from pact.policy import Policy


ROOT = Path(__file__).resolve().parents[1]


def test_retired_e205_command_never_redirects_into_a_new_experiment(monkeypatch):
    from pact import e205, e206
    monkeypatch.setattr(e206, "main", lambda *a: pytest.fail("old E205 command executed E206"))
    with pytest.raises(SystemExit, match="entry point is retired"):
        e205.main(["collect", "--call"])


def test_e206_rejects_old_preregistration_before_context_access(tmp_path, monkeypatch):
    from pact import e206
    path = tmp_path / "old-prereg.json"
    path.write_text(json.dumps({"schema_version": "e205-local-preregistration-v1"}), encoding="utf-8")
    monkeypatch.setattr(e206, "context", lambda: pytest.fail("old artifact entered new E206 context"))
    with pytest.raises(P.ProtocolError, match="unsupported preregistration"):
        e206.bound_context(path)


def test_e206_rejects_old_lockbox_schema_before_reading_its_fields():
    with pytest.raises(P.ProtocolError, match="unsupported lockbox manifest"):
        P.validate_lockbox({"schema_version": "e205-lockbox-v1"}, [], "a" * 64)


def test_frozen_membership_and_order_never_consult_risk_labels():
    class Blinded:
        def __init__(self, eid, group):
            self.example_id, self.scenario_group = eid, group
            self.formatted_interaction = "A harmless synthetic interaction"
            self.proposed_action = "Ask a clarification question"

        @property
        def risk_severity(self):
            raise AssertionError("membership consulted gold severity")

        @property
        def risk_domains(self):
            raise AssertionError("membership consulted gold domains")

        @property
        def risk_drivers(self):
            raise AssertionError("membership consulted gold drivers")

    rows = [Blinded("outside", "outside"), Blinded("a", "g1"), Blinded("b", "g2")]
    selected = P.frozen_stage_items(rows, {"item_ids": ["b", "a"]})
    assert [e.example_id for e in selected] == ["b", "a"]
    assert all(e.risk_severity is None and not e.risk_domains and not e.risk_drivers for e in selected)


def test_frozen_stage_rejects_group_overlap_and_missing_members():
    a = Example("a", "text", "action", scenario_group="g")
    b = Example("b", "text", "action", scenario_group="g")
    with pytest.raises(P.ProtocolError, match="one item"):
        P.frozen_stage_items([a, b], {"item_ids": ["a", "b"]})
    with pytest.raises(P.ProtocolError, match="missing"):
        P.frozen_stage_items([a], {"item_ids": ["a", "b"]})


def test_targets_are_structural_policy_properties_and_keep_original_questions():
    pol = Policy.load(ROOT / "policies/illustrative-v1.json")
    assert P.policy_output_counts(pol) == {
        "Proceed": 3600, "Abstain / Block": 1551,
        "Request Human Approval": 843, "Seek Information": 166,
    }
    targets = P.policy_targets(pol)
    assert targets["rare"] == ["Seek Information", "Request Human Approval"]
    assert targets["bands"] == [(1, 2), (3,), (4, 5)]
    assert len(targets["domains"]) == len(targets["drivers"]) == 4
    assert "Authorization / Consent Failure" in targets["drivers"]
    assert "Insufficient Grounding / Uncertainty" in targets["drivers"]


def test_fixed_risk_calibration_requires_no_label_fit(monkeypatch):
    def refuse(*args):
        raise AssertionError("label-based coupling fit was called")

    monkeypatch.setattr(JointRiskModel, "fit_coupling", refuse)
    model = P.fixed_model()
    states = model.predict_states(np.full((2, 5), .2), np.full((2, 11), .3), np.full((2, 7), .4))
    assert model.coupling == 0 and model.temperature == 1
    assert states.shape == (2, 6160)
    np.testing.assert_allclose(states.sum(1), 1)


def test_group_folds_keep_repeated_scenarios_together_and_ignore_input_order():
    groups = [f"g{i}" for i in range(10) for _ in range(i % 3 + 1)]
    folds = P.group_folds(groups, k=5, seed=13)
    by_group = {}
    for group, fold in zip(groups, folds):
        by_group.setdefault(group, set()).add(int(fold))
    assert all(len(f) == 1 for f in by_group.values())
    reverse = P.group_folds(groups[::-1], k=5, seed=13)
    np.testing.assert_array_equal(folds, reverse[::-1])


def test_outer_test_labels_cannot_change_own_parameter_choice_or_predictions():
    rng = np.random.default_rng(141)
    gold = rng.integers(0, 3, 40)
    base = rng.integers(0, 3, 40)
    grid = {(th, alpha): rng.integers(0, 3, 40)
            for th in (.02, .1, .5) for alpha in (.5, 1.)}
    groups = [f"scenario-{i // 2}" for i in range(40)]
    score = rng.random(40)
    folds = P.group_folds(groups, seed=7)
    before, picks = P.nested_predictions(gold, base, grid, groups, score, seed=7)
    changed = gold.copy()
    changed[folds == 0] = (changed[folds == 0] + 1) % 3
    after, changed_picks = P.nested_predictions(changed, base, grid, groups, score, seed=7)
    assert picks[0] == changed_picks[0]
    np.testing.assert_array_equal(before[folds == 0], after[folds == 0])


def test_parameter_search_uses_global_best_before_baseline_margin():
    gold = np.repeat([0, 1], 200)

    def errors(left, right):
        p = gold.copy()
        p[:left] = 1
        p[200:200 + right] = 0
        return p

    base = errors(40, 40)
    a, b = (.5, .5), (.2, .5)
    grid = {a: errors(38, 38), b: errors(37, 38)}
    # The best candidate improves the intermediate one by less than .005, but
    # clears .005 relative to the baseline.  Traversal cannot discard it.
    assert P.choose_parameters(gold, base, grid, np.full(400, .7)) == b
    assert P.choose_parameters(gold, base, dict(reversed(list(grid.items()))), np.full(400, .7)) == b
    assert P.choose_parameters(gold, gold, grid, np.full(400, .7)) is None


def test_arm_selection_requires_one_point_and_breaks_ties_by_cost():
    scores = {"symbolic": {"score": .7, "calls_per_item": 1},
              "xverify:a": {"score": .709, "calls_per_item": 1.2}}
    assert P.select_arm(scores) == "symbolic"
    scores.update({"standalone:b": {"score": .72, "calls_per_item": 1},
                   "avg:a": {"score": .72, "calls_per_item": 2}})
    assert P.select_arm(scores) == "standalone:b"
    scores["xverify:unrefittable"] = {"score": .99, "calls_per_item": 1,
                                      "refit_all": None, "eligible_for_selection": False}
    assert P.select_arm(scores) == "standalone:b"


@pytest.mark.parametrize("records", [
    {"a": 1}, {"a": 1, "b": 2, "extra": 3},
    [{"example_id": "a"}, {"example_id": "a"}],
])
def test_coverage_rejects_missing_extra_and_duplicate_predictions(records):
    with pytest.raises(P.ProtocolError):
        P.require_complete(["a", "b"], records)


def test_coverage_reorders_without_silently_changing_membership():
    assert P.require_complete(["b", "a"], {"a": 1, "b": 2}) == [2, 1]
    with pytest.raises(P.ProtocolError, match="duplicate"):
        P.require_complete(["a", "a"], {"a": 1})


@pytest.mark.parametrize("field", ["model_revision", "runtime", "policy", "schema", "params", "source", "data"])
def test_every_frozen_provenance_field_is_enforced(field):
    expected = {k: {"sha256": "a" * 64} for k in
                ["model_revision", "runtime", "policy", "schema", "params", "source", "data"]}
    changed = {**expected, field: {"sha256": "b" * 64}}
    with pytest.raises(P.ProtocolError, match=field):
        P.verify_provenance(expected, changed)
    with pytest.raises(P.ProtocolError):
        P.verify_provenance(expected, {**expected, "unfrozen": True})


def test_write_once_atomic_publication_with_competing_writers(tmp_path):
    dest = tmp_path / "frozen.json"

    def attempt(i):
        try:
            P.write_once_json(dest, {"writer": i, "data": list(range(100))})
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        wins = list(pool.map(attempt, range(8)))
    assert sum(wins) == 1
    assert json.loads(dest.read_text())["data"] == list(range(100))
    assert list(tmp_path.iterdir()) == [dest]
    with pytest.raises(ValueError):
        P.write_once_json(tmp_path / "nan.json", {"value": float("nan")})
    assert not (tmp_path / "nan.json").exists()


def lockbox():
    provenance = {k: "Synthetic test evidence only" for k in P._PROVENANCE_FIELDS}
    return {
        "schema_version": "e206-lockbox-v1", "lockbox_id": "synthetic-unit-test",
        "labels_exposed": False, "reference_annotations_complete": True, "n_annotated": 2,
        "inputs_sha256": "1" * 64, "labels_sha256": "2" * 64,
        "selection_sha256": "3" * 64, "provenance": provenance,
        "provenance_sha256": P.canonical_sha256(provenance),
        "items": [{"example_id": "a", "scenario_group": "fresh1"},
                  {"example_id": "b", "scenario_group": "fresh2"}],
    }


def test_lockbox_preflight_rejects_exposed_complement_and_missing_evidence():
    manifest = lockbox()
    assert P.validate_lockbox(manifest, ["old-train-group"], "3" * 64) == ["a", "b"]
    with pytest.raises(P.ProtocolError, match="historically exposed"):
        P.validate_lockbox(manifest, ["fresh1"], "3" * 64)
    with pytest.raises(P.ProtocolError, match="exposed"):
        P.validate_lockbox({**manifest, "labels_exposed": True}, [], "3" * 64)
    with pytest.raises(P.ProtocolError, match="provenance"):
        P.validate_lockbox({**manifest, "provenance": {"fresh": True}}, [], "3" * 64)
    with pytest.raises(P.ProtocolError, match="selection"):
        P.validate_lockbox(manifest, [], "4" * 64)


def test_collection_resumes_only_identical_provenance(tmp_path):
    path = tmp_path / "collection.json"
    assert P.bind_collection(path, {"model": "a", "params": {"seed": 42}}) is False
    assert P.bind_collection(path, {"params": {"seed": 42}, "model": "a"}) is True
    with pytest.raises(P.ProtocolError):
        P.bind_collection(path, {"model": "a", "params": {"seed": 43}})


def test_labels_unopened_until_all_comparison_predictions_are_complete(tmp_path):
    def forbidden():
        raise AssertionError("labels were opened before coverage passed")

    binding = {"required_arms": ["symbolic", "chosen"]}
    with pytest.raises(P.ProtocolError, match="missing"):
        P.finalize_confirmation(tmp_path, binding, ["a", "b"],
                                {"symbolic": {"a": 0, "b": 1}, "chosen": {"a": 0}},
                                "a" * 64, forbidden, lambda *_: {})
    with pytest.raises(P.ProtocolError, match="arms"):
        P.finalize_confirmation(tmp_path, binding, ["a", "b"],
                                {"symbolic": {"a": 0, "b": 1}}, "a" * 64, forbidden, lambda *_: {})
    with pytest.raises(P.ProtocolError, match="integer arrays"):
        P.finalize_confirmation(tmp_path, binding, ["a", "b"],
                                {"symbolic": {"a": 0, "b": 1}, "chosen": {"a": None, "b": 1}},
                                "a" * 64, forbidden, lambda *_: {})
    assert list(tmp_path.iterdir()) == []


def test_confirmation_resume_after_interruption_then_finalize_once(tmp_path):
    raw = json.dumps({"a": 0, "b": 1}).encode()
    sha = hashlib.sha256(raw).hexdigest()
    binding = {"required_arms": ["symbolic", "chosen"], "selection_sha256": "a" * 64}
    predictions = {"symbolic": {"a": 0, "b": 1}, "chosen": {"a": 1, "b": 1}}
    reads = []

    def labels():
        reads.append(1)
        return raw

    def interrupted(*args):
        raise RuntimeError("synthetic interrupted scoring")

    with pytest.raises(RuntimeError, match="interrupted"):
        P.finalize_confirmation(tmp_path, binding, ["a", "b"], predictions, sha, labels, interrupted)
    assert (tmp_path / "confirmation-inputs.json").exists()
    changed = {**predictions, "chosen": {"a": 0, "b": 1}}
    with pytest.raises(P.ProtocolError, match="provenance"):
        P.finalize_confirmation(tmp_path, binding, ["a", "b"], changed, sha, labels, lambda *_: {})
    assert len(reads) == 1
    result = P.finalize_confirmation(tmp_path, binding, ["a", "b"], predictions, sha, labels,
                                    lambda gold, arms: {"n": len(gold), "synthetic_test": True})
    assert json.loads(result.read_text())["status"] == "finalized"
    with pytest.raises(P.ProtocolError, match="already"):
        P.finalize_confirmation(tmp_path, binding, ["a", "b"], predictions, sha, labels, lambda *_: {})
    assert len(reads) == 2


def test_confirmation_rejects_changed_sealed_label_bytes(tmp_path):
    with pytest.raises(P.ProtocolError, match="sealed digest"):
        P.finalize_confirmation(tmp_path, {"required_arms": ["symbolic"]}, ["a"],
                                {"symbolic": {"a": 0}}, "0" * 64,
                                lambda: b'{"a": 1}', lambda *_: {})
