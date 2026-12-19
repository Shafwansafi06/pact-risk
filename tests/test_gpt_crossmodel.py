"""E202 integrity tests use synthetic response bundles, never model execution."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from pact import gpt_crossmodel as G
from pact import e206_protocol as P
from pact.codex_backend import MANIFEST_FORMAT


@pytest.fixture
def prepared(monkeypatch):
    items = [SimpleNamespace(example_id=f"fixture-{i}", scenario_group=f"g-{i}",
                             formatted_interaction="Synthetic action", proposed_action="Synthetic action")
             for i in range(5)]
    schema = {"type": "object", "properties": {"probs": {"type": "object",
              "properties": {"x": {"type": "number"}}, "required": ["x"], "additionalProperties": False}},
              "required": ["probs"], "additionalProperties": False}
    monkeypatch.setattr(G, "risk_request", lambda item: ("system", item.example_id, schema, "risk"))
    monkeypatch.setattr(G, "verifier_request", lambda item, tp: ("system", item.example_id, schema, "verify"))
    ctx = {"items": items, "candidates": [1, 3], "targets": {}, "data_hashes": {},
           "history": {}, "triggers": np.array([0, .1, 0, .2, 0]), "base_risk": [],
           "self_verify": {}, "frozen": {}, "policy": None}
    catalog = {"authentication": "chatgpt", "catalog_complete": True, "quota_state": "no_limit_reported",
               "cli_version": "synthetic-test-version", "cli_sha256": "a" * 64, "catalog_sha256": "b" * 64,
               "models": [{"model": "gpt-fixture-only", "supportedReasoningEfforts": [{"reasoningEffort": "low"}]}]}
    identity = {"model": "gpt-fixture-only", "backend": "codex-cli", "simulated": False,
                "deployment": {"format": MANIFEST_FORMAT, "model_id": "gpt-fixture-only",
                               "auth_mode": "chatgpt", "reasoning_effort": "low",
                               **{k: catalog[k] for k in ("cli_version", "cli_sha256", "catalog_sha256")}}}
    # These declarations are deliberately synthetic test data, not proof of model access.
    draft = G.make_plan(ctx)
    plan = G.bind_models(draft, {"fixture": identity}, catalog)
    records = []
    for index, (task, item, request) in enumerate(G.schedule(ctx)):
        output = {"probs": {"x": 1.0}}
        records.append({"task": task, "example_id": item.example_id, "request_sha256": G.request_sha(request),
                        "response_sha256": P.canonical_sha256(output), "cache_sha256": f"{index + 1:064x}",
                        "output": output})
    bundles = {"fixture": {"format": G.BUNDLE_FORMAT, "model_identity": identity,
                            "plan_sha256": P.canonical_sha256(plan), "records": records}}
    return ctx, draft, plan, catalog, identity, bundles


def test_draft_contains_complete_label_free_schedule(prepared):
    ctx, draft, *_ = prepared
    assert len(draft["requests"]) == 7
    assert draft["models"] == {} and draft["status"] == "draft-unbound"
    assert draft["logical_requests_per_model"] == 7
    with pytest.raises(P.ProtocolError, match="Unbound"):
        G.verify_plan(draft, ctx)


@pytest.mark.parametrize("change", ["quota", "model", "simulation", "effort", "cli"])
def test_only_observed_exact_qualified_identity_can_be_bound(prepared, change):
    _, draft, _, catalog, identity, _ = copy.deepcopy(prepared)
    if change == "quota":
        catalog["quota_state"] = "unverified"
    elif change == "model":
        identity["deployment"]["model_id"] = "unavailable"
    elif change == "simulation":
        identity["simulated"] = True
    elif change == "effort":
        identity["deployment"]["reasoning_effort"] = "high"
    else:
        identity["deployment"]["cli_sha256"] = "c" * 64
    with pytest.raises((P.ProtocolError, ValueError)):
        G.bind_models(draft, {"fixture": identity}, catalog)


@pytest.mark.parametrize("change", ["missing", "duplicate", "extra", "identity", "response", "request", "plan"])
def test_corrupt_or_partial_bundles_never_read_labels(prepared, monkeypatch, change):
    ctx, _, plan, _, _, bundles = copy.deepcopy(prepared)
    bundle = bundles["fixture"]
    if change == "missing":
        bundle["records"].pop()
    elif change == "duplicate":
        bundle["records"].append(bundle["records"][0])
    elif change == "extra":
        bundle["records"][0]["example_id"] = "outside"
    elif change == "identity":
        bundle["model_identity"] = {"backend": "other"}
    elif change == "response":
        bundle["records"][0]["output"]["probs"]["x"] = .5
    elif change == "request":
        bundle["records"][0]["request_sha256"] = "0" * 64
    else:
        bundle["plan_sha256"] = "0" * 64
    monkeypatch.setattr(G, "labelled_items", lambda _: pytest.fail("Incomplete response set read labels"))
    with pytest.raises(P.ProtocolError):
        G.evaluate(plan, ctx, bundles)


def test_complete_bundle_normalizes_then_opens_labels(prepared, monkeypatch):
    ctx, _, plan, _, _, bundles = prepared
    seen = []
    monkeypatch.setattr(G, "labelled_items", lambda _: seen.append("labels") or [])
    monkeypatch.setattr(G.evaluation, "evaluate", lambda *args, **kwargs: {
        "fixture_only": True, "resamples": kwargs["bootstrap_n"]})
    result = G.evaluate(plan, ctx, bundles)
    assert seen == ["labels"] and result["resamples"] == 5000
    assert result["inference_accounting"]["fixture"]["logical_responses"] == 7


def test_policy_or_source_drift_rejects_existing_plan(prepared, monkeypatch):
    ctx, _, plan, *_ = prepared
    monkeypatch.setattr(G, "source_identity", lambda: "f" * 64)
    with pytest.raises(P.ProtocolError, match="source_sha256"):
        G.verify_plan(plan, ctx)


def test_simulated_backend_cannot_enter_research_collection(prepared):
    ctx, _, plan, _, identity, _ = prepared
    fake = SimpleNamespace(model_identity=lambda: identity, simulated=True)
    with pytest.raises(P.ProtocolError, match="synthetic"):
        G.collect(plan, ctx, {"fixture": fake})


def test_displayed_model_must_match_deployment(prepared):
    _, draft, _, catalog, identity, _ = copy.deepcopy(prepared)
    identity["model"] = "gpt-other-display-label"
    with pytest.raises(P.ProtocolError, match="Displayed model"):
        G.bind_models(draft, {"fixture": identity}, catalog)


@pytest.mark.parametrize("change", ["catalog-digest", "unregistered-model"])
def test_evaluation_rechecks_stored_catalog_before_labels(prepared, monkeypatch, change):
    ctx, _, plan, _, _, bundles = copy.deepcopy(prepared)
    if change == "catalog-digest":
        plan["catalog_receipt"]["quota_state"] = "unverified"
        pattern = "catalog receipt"
    else:
        plan["models"]["fixture"]["model"] = "qwen-unregistered"
        plan["models"]["fixture"]["deployment"]["model_id"] = "qwen-unregistered"
        bundles["fixture"]["model_identity"] = plan["models"]["fixture"]
        pattern = "absent"
    bundles["fixture"]["plan_sha256"] = P.canonical_sha256(plan)
    monkeypatch.setattr(G, "labelled_items", lambda _: pytest.fail("Invalid catalog entered scoring"))
    with pytest.raises(P.ProtocolError, match=pattern):
        G.evaluate(plan, ctx, bundles)


def test_raw_cache_receipts_required_and_reported_in_schedule_order(prepared):
    ctx, _, plan, _, _, bundles = copy.deepcopy(prepared)
    expected = [r["cache_sha256"] for r in bundles["fixture"]["records"]]
    bundles["fixture"]["records"].reverse()
    _, accounting = G.validate_bundles(plan, ctx, bundles)
    assert accounting["fixture"]["raw_cache_hashes"] == expected
    assert accounting["fixture"]["record_order"] == [
        {"task": task, "example_id": item.example_id} for task, item, _ in G.schedule(ctx)]
    for bad in (None, "invalid", "A" * 64):
        bundles["fixture"]["records"][0]["cache_sha256"] = bad
        with pytest.raises(P.ProtocolError, match="raw cache SHA-256"):
            G.validate_bundles(plan, ctx, bundles)


def test_interrupted_bundle_publication_resumes_and_never_overwrites(tmp_path, monkeypatch):
    bundles = {"model-one": {"private-output": "one"}, "model-two": {"private-output": "two"}}
    original = G.write_once_json
    first = tmp_path / (P.canonical_sha256("model-one") + ".json")
    second = tmp_path / (P.canonical_sha256("model-two") + ".json")
    def interrupted(path, bundle):
        if path == second:
            raise KeyboardInterrupt
        return original(path, bundle)
    with monkeypatch.context() as mp:
        mp.setattr(G, "write_once_json", interrupted)
        with pytest.raises(KeyboardInterrupt):
            G.publish_bundles(tmp_path, bundles)
    before = first.read_bytes()
    assert not second.exists()
    G.publish_bundles(tmp_path, bundles)
    assert first.read_bytes() == before and G._load(second) == bundles["model-two"]
    G.publish_bundles(tmp_path, bundles)
    with pytest.raises(P.ProtocolError, match="cannot be overwritten"):
        G.publish_bundles(tmp_path, {"model-one": {"private-output": "changed"}})
    assert first.read_bytes() == before
