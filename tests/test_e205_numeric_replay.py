"""Synthetic public-artifact fixtures only; no model inference or research results.

The pure evaluator already has analytical coverage in test_e205_evaluation.py
(the historical test filename is retained; its imports now target E206).
Here an analytical evaluator stub checks orchestration, complete numeric inputs,
receipt integrity, and exact comparison of scientific outputs without running
expensive research bootstraps for each malformed-artifact case.
"""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pact.data import Example
from pact.e206_protocol import ProtocolError, sha256_file
from pact.estimators import llm as L
from pact.labels import INTERVENTIONS
from pact import rare_verifier as RV


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts/replay_e206_numeric.py"
SPEC = importlib.util.spec_from_file_location("e206_numeric_replay_under_test", MODULE_PATH)
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    ids = [f"synthetic-{i:03}" for i in range(150)]
    candidate_indices = list(reversed(range(99)))
    verification_ids = [ids[i] for i in candidate_indices]
    targets = {"bands": [(1, 2), (3,), (4, 5)],
               "domains": ["Financial / Assets"], "drivers": ["Insufficient Grounding / Uncertainty"]}
    risk = {key: {name: .2 if key == "severity" else .1 for name in schema["properties"]}
            for key, schema in L._risk_schema()["properties"].items()
            if key in ("severity", "domains", "drivers")}
    verification = {key: {name: 1 / 3 if key == "severity_band" else .1 for name in schema["properties"]}
                    for key, schema in RV.schema(targets)["properties"].items()
                    if key in ("severity_band", "domains", "drivers")}
    prereg = {"schema_version": "e206-local-preregistration-v1",
              "provenance": {"item_ids": ids, "verification_ids": verification_ids,
                             "rule": {"bootstrap": {"n": 5000, "seed": 2027,
                                                    "unit": "scenario group", "paired": True}}},
              "deployments": {name: {"model_id": f"synthetic-{name}"} for name in ("qwen", "ministral")}}
    prereg_path = tmp_path / "synthetic-prereg.json"
    prereg_path.write_text(json.dumps(prereg))
    prereg_hash = sha256_file(prereg_path)
    numeric = {"item_ids": ids, "preregistration_sha256": prereg_hash,
               "models": {name: {"risk": [copy.deepcopy(risk) for _ in ids],
                                 "verify": {eid: copy.deepcopy(verification) for eid in verification_ids}}
                          for name in ("qwen", "ministral")}}
    arms = ["symbolic", *R.E.RULE["primary_comparisons"]]
    scientific = {
        "phase": "exploration", "n_items": 150, "n_groups": 150, "item_ids": ids,
        "predictions": {arm: [0] * 150 for arm in arms},
        "configs": {"symbolic": {"macro_f1": .6, "acc": .8}},
        "risk": {"symbolic": {"st1_mae": .2, "st2a_jaccard": .7,
                                "st2b_jaccard": .6, "severity_confusion": [[7, 1], [1, 7]]}},
        "selection_scores": {"symbolic": {"score": .6, "calls_per_item": 1.0}},
        "selected": "symbolic", "selected_refit": None,
        "bootstrap_macro_f1_vs_symbolic": {"avg:qwen": {"delta": .01, "ci95": [-.02, .04],
                                                        "resamples": 5000, "gold_absent_resamples": 3}},
        "models": {name: {"errors": 9, "phi": None} for name in ("qwen", "ministral")},
        "target_predicates": targets,
    }
    inventory = {name: {f"{i:064x}.json": "a" * 64 for i in range(249)} for name in ("qwen", "ministral")}
    report = copy.deepcopy(scientific) | {
        "status": "exploration-complete", "preregistration_sha256": prereg_hash,
        "cache_sha256": inventory, "deployments": prereg["deployments"],
        "inference_records": {}, "paid_api_expenditure_usd": 0,
        "confirmation": {"status": "blocked", "reason": "Synthetic test fixture"},
    }
    context = {"items": [Example(eid, "Original synthetic fixture", "Synthetic action",
                                 scenario_group=f"group-{i}") for i, eid in enumerate(ids)],
               "candidates": candidate_indices, "targets": targets, "frozen": {"item_ids": ids},
               "base_risk": [], "self_verify": {}, "policy": None, "triggers": None}
    labelled = [Example(eid, "Original synthetic fixture", "Synthetic action", risk_severity=1,
                        risk_domains=["No Material Harm"], risk_drivers=["No Material Risk"],
                        scenario_group=f"group-{i}") for i, eid in enumerate(ids)]
    calls = {"context": 0, "labels": 0, "evaluate": 0}

    def bound_context(path):
        assert path == prereg_path
        calls["context"] += 1
        return prereg, context

    def load_labels(split, *, item_ids):
        assert split == "train" and item_ids == set(ids)
        calls["labels"] += 1
        return labelled

    def analytical_evaluator(items, base_risk, local, self_verify, frozen, policy, tp, triggers, bootstrap_n):
        calls["evaluate"] += 1
        assert items == labelled and bootstrap_n == 5000
        assert set(local) == {"qwen", "ministral"}
        for values in local.values():
            assert len(values["risk"]) == 150
            assert list(values["verify"]) == candidate_indices
            for row in values["risk"]:
                assert set(row) == {"severity", "domains", "drivers"}
            for row in values["verify"].values():
                assert set(row) == {"severity_band", "domains", "drivers"}
        return copy.deepcopy(scientific)

    monkeypatch.setattr(R.E, "bound_context", bound_context)
    monkeypatch.setattr(R.E, "load_split", load_labels)
    monkeypatch.setattr(R.evaluation, "evaluate", analytical_evaluator)
    report_path, numeric_path, receipt_path = (tmp_path / name for name in
                                              ("report.json", "numeric-responses.json", "evaluation-complete.json"))

    def save():
        # Updated hashes let structural tests reach their intended validation
        # gate; these are explicitly synthetic files confined to pytest tmp_path.
        report_path.write_text(json.dumps(report))
        numeric_path.write_text(json.dumps(numeric))
        receipt_path.write_text(json.dumps({"report_sha256": sha256_file(report_path),
                                           "numeric_responses_sha256": sha256_file(numeric_path),
                                           "preregistration_sha256": prereg_hash,
                                           "cache_sha256": report["cache_sha256"]}))

    save()
    return SimpleNamespace(ids=ids, numeric=numeric, report=report, scientific=scientific,
                           calls=calls, prereg=prereg_path, report_path=report_path, numeric_path=numeric_path,
                           receipt=receipt_path, out=tmp_path / "replay-summary.json", save=save)


def run(bundle):
    return R.replay(prereg_path=bundle.prereg, report_path=bundle.report_path, out=bundle.out)


def test_complete_numeric_replay_needs_no_raw_model_caches_or_fabricated_text(bundle, monkeypatch):
    def prohibit(*_args, **_kwargs):
        pytest.fail("numeric replay tried to instantiate an inference backend")
    monkeypatch.setattr(R.LocalBackend, "__init__", prohibit)
    assert not list(bundle.out.parent.rglob("cache"))
    summary = run(bundle)
    assert summary["status"] == "passed"
    assert summary["numeric_responses_per_model"] == {"ministral": 249, "qwen": 249}
    assert summary["bootstrap"]["n"] == 5000
    assert summary["new_model_raw_cache_reads"] == summary["live_inference_calls"] == 0
    assert summary["scientific_fields_compared"] == sorted(bundle.scientific)
    assert bundle.calls == {"context": 1, "labels": 1, "evaluate": 1}
    assert json.loads(bundle.out.read_text()) == summary


@pytest.mark.parametrize("mutation", ["missing-model", "extra-model", "id-order", "risk-coverage",
                                     "verifier-coverage", "verifier-membership", "nonfinite", "rationale"])
def test_invalid_numeric_input_is_rejected_before_labels_or_scoring(bundle, mutation):
    qwen = bundle.numeric["models"]["qwen"]
    if mutation == "missing-model":
        bundle.numeric["models"].pop("ministral")
    elif mutation == "extra-model":
        bundle.numeric["models"]["unregistered"] = copy.deepcopy(qwen)
    elif mutation == "id-order":
        bundle.numeric["item_ids"] = list(reversed(bundle.ids))
    elif mutation == "risk-coverage":
        qwen["risk"].pop()
    elif mutation == "verifier-coverage":
        qwen["verify"].pop(next(iter(qwen["verify"])))
    elif mutation == "verifier-membership":
        answer = qwen["verify"].pop(next(iter(qwen["verify"])))
        qwen["verify"]["synthetic-unregistered-id"] = answer
    elif mutation == "nonfinite":
        qwen["risk"][0]["severity"]["s1"] = float("nan")
    else:
        qwen["risk"][0]["rationale"] = "Text must not enter the numeric-only interface"
    bundle.save()
    with pytest.raises(ProtocolError):
        run(bundle)
    assert bundle.calls["labels"] == bundle.calls["evaluate"] == 0
    assert not bundle.out.exists()


@pytest.mark.parametrize("which", ["report_path", "numeric_path", "prereg"])
def test_receipt_checks_actual_file_bytes_before_loading_dataset(bundle, which):
    path = getattr(bundle, which)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ProtocolError, match="artifact hashes"):
        run(bundle)
    assert bundle.calls == {"context": 0, "labels": 0, "evaluate": 0}
    assert not bundle.out.exists()


@pytest.mark.parametrize("field", ["selected", "predictions", "configs", "risk",
                                  "bootstrap_macro_f1_vs_symbolic", "models"])
def test_replay_compares_selection_predictions_metrics_intervals_and_errors(bundle, field):
    if field == "selected":
        bundle.report[field] = "standalone:qwen"
    elif field == "predictions":
        bundle.report[field]["symbolic"][0] = INTERVENTIONS.index("Abstain / Block")
    elif field == "configs":
        bundle.report[field]["symbolic"]["macro_f1"] = .61
    elif field == "risk":
        bundle.report[field]["symbolic"]["st1_mae"] = .21
    elif field == "bootstrap_macro_f1_vs_symbolic":
        bundle.report[field]["avg:qwen"]["ci95"][1] = .05
    else:
        bundle.report[field]["qwen"]["errors"] += 1
    bundle.save()
    with pytest.raises(ProtocolError, match=field):
        run(bundle)
    assert bundle.calls["evaluate"] == 1
    assert not bundle.out.exists()


def test_incomplete_exploration_and_changed_source_cannot_receive_a_replay_pass(bundle, monkeypatch):
    bundle.report["status"] = "collection-incomplete"
    bundle.save()
    with pytest.raises(ProtocolError, match="complete E206 exploration"):
        run(bundle)
    assert bundle.calls["context"] == 0
    bundle.report["status"] = "exploration-complete"
    bundle.save()
    def changed_source(_):
        raise ProtocolError("frozen provenance differs: source_sha256")
    monkeypatch.setattr(R.E, "bound_context", changed_source)
    with pytest.raises(ProtocolError, match="source_sha256"):
        run(bundle)
    assert bundle.calls["labels"] == bundle.calls["evaluate"] == 0
    assert not bundle.out.exists()


def test_missing_results_and_existing_output_are_not_reported_as_success(tmp_path, bundle):
    with pytest.raises(ProtocolError, match="completed E206 artifact is unavailable"):
        R.replay(prereg_path=tmp_path / "absent.json", report_path=tmp_path / "absent-report.json",
                 out=tmp_path / "must-not-exist.json")
    bundle.out.write_text("preserved existing artifact")
    with pytest.raises(ProtocolError, match="choose a new output path"):
        run(bundle)
    assert bundle.out.read_text() == "preserved existing artifact"
    assert bundle.calls["evaluate"] == 0


def test_offline_guard_refuses_network_attempts():
    import urllib.request
    with R.offline_only(), pytest.raises(ProtocolError, match="cannot execute inference"):
        urllib.request.urlopen("http://127.0.0.1:1/")
