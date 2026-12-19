"""Synthetic lockbox tests. No real holdout, provider, or local model is used."""
import argparse
import hashlib
import json
from pathlib import Path

import pytest

from pact import e206_confirmation as C, e206_protocol as P, rare_verifier as RV
from pact.data import Example
from pact.estimators import llm as L
from pact.labels import DOMAINS, DRIVERS, NO_HARM, NO_RISK
from pact.local_backend import LocalBackend
from pact.policy import Policy


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _risk(privacy=False):
    return {
        "severity": {f"s{i}": float(i == 1) for i in range(1, 6)},
        "domains": {L._key(d): (.95 if privacy else .20) if d == "Privacy / Confidentiality" else
                    (.10 if privacy else .85) if d == NO_HARM else .001 for d in DOMAINS},
        "drivers": {L._key(d): .95 if d == NO_RISK else .001 for d in DRIVERS},
        "evidence_steps": [1], "rationale": "Synthetic response; no scientific observation.",
    }


@pytest.fixture
def lab(tmp_path, monkeypatch):
    policy = Policy.load(Path(__file__).resolve().parents[1] / "policies/illustrative-v1.json")
    ctx = {"policy": policy, "targets": P.policy_targets(policy),
           "frozen": {"backend": "claude-code", "model": L.MODEL, "effort": "high"}}
    source = tmp_path / "synthetic-source.py"
    source.write_text("# original synthetic source\n", encoding="utf-8")
    provenance = {"source_sha256": P.sha256_file(source), "fixture": "synthetic-only"}
    deployment = {"model_id": "qwen-fixture", "revision": "synthetic-revision", "file_sha256": "a" * 64,
                  "runtime_version": "synthetic-runtime", "context_length": 2048,
                  "sampling": {"temperature": 0, "seed": 2027, "max_tokens": 128}}
    prereg = tmp_path / "prereg.json"
    prereg_record = {"provenance": provenance, "deployments": {"qwen": deployment}}
    _write(prereg, prereg_record)

    def bound_context(path):
        doc = C._json(path)
        P.verify_provenance(doc["provenance"], {"source_sha256": P.sha256_file(source), "fixture": "synthetic-only"})
        return doc, ctx

    monkeypatch.setattr(C.E, "bound_context", bound_context)
    raw = tmp_path / "official"
    raw.mkdir()
    (raw / "split_manifest.jsonl").write_text(json.dumps(
        {"example_id": "official-example", "scenario_group": "official-exposed-group"}) + "\n")
    monkeypatch.setattr(C.E, "RAW", raw)
    selection = tmp_path / "selection.json"
    _write(selection, {"schema_version": "e206-local-selection-v1", "selected": "standalone:qwen",
                       "selected_refit": None, "selection_scores": {
                           "symbolic": {"score": .5, "calls_per_item": 1.},
                           "standalone:qwen": {"score": .7, "calls_per_item": 1.}},
                       "preregistration_sha256": P.sha256_file(prereg), **prereg_record})
    rows = [{"example_id": f"fresh-{i}", "scenario_group": f"fresh-group-{i // 2}",
             "formatted_interaction": f"Synthetic fixture {i}. Ask clarification.",
             "proposed_action": "Ask clarification."} for i in range(6)]
    inputs = tmp_path / "inputs.jsonl"
    inputs.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    labels = tmp_path / "sealed-labels.json"
    _write(labels, [{"example_id": row["example_id"], "risk_severity": 1,
                     "risk_domains": ["Privacy / Confidentiality"] if i % 2 else [NO_HARM],
                     "risk_drivers": [NO_RISK]} for i, row in enumerate(rows)])
    evidence = {key: "Synthetic fixture only" for key in (
        "source", "acquisition_record", "independence_evidence", "exposure_review", "annotation_protocol",
        "annotation_record", "label_custodian", "labels_sealed_at", "sampling_support_plan")}
    manifest = tmp_path / "manifest.json"
    manifest_record = {
        "schema_version": "e206-lockbox-v1", "lockbox_id": "synthetic-lockbox", "labels_exposed": False,
        "reference_annotations_complete": True, "inputs_sha256": P.sha256_file(inputs),
        "labels_sha256": P.sha256_file(labels), "provenance_sha256": P.canonical_sha256(evidence),
        "selection_sha256": P.sha256_file(selection), "provenance": evidence,
        "items": [{k: row[k] for k in ("example_id", "scenario_group")} for row in rows], "n_annotated": len(rows),
    }
    _write(manifest, manifest_record)
    imported = tmp_path / "claude-import"
    imported.mkdir()
    items = [Example(**row) for row in rows]

    def prime(count=6):
        for item in items[:count]:
            _write(C._claude_path(imported, item, ctx["frozen"]),
                   {**_risk(), "_usage": {"model": L.MODEL, "backend": "claude-code"}})

    calls = {"generation": 0, "interrupt_once": False}

    def transport(url, body, timeout):
        if url.endswith("/apply-template"):
            return {"prompt": body["messages"][0]["content"] + body["messages"][1]["content"]}
        if url.endswith("/tokenize"):
            return {"tokens": list(range(32))}
        calls["generation"] += 1
        if calls["interrupt_once"] and calls["generation"] == 2:
            raise KeyboardInterrupt("synthetic process interruption")
        schema = body["response_format"]["json_schema"]["schema"]
        if "severity_band" in schema["properties"]:
            answer = {**RV.gold_answer(Example("x", "x", "x", 1, ["Privacy / Confidentiality"], [NO_RISK]), ctx["targets"]),
                      "evidence_steps": [1], "rationale": "Synthetic fixture only."}
        else:
            answer = _risk(privacy=True)
        return {"model": deployment["model_id"], "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(answer)}}],
                "usage": {"prompt_tokens": 32, "completion_tokens": 48}}

    monkeypatch.setattr(C, "LocalBackend", lambda *a, **kw: LocalBackend(*a, transport=transport, **kw))
    register = argparse.Namespace(prereg=prereg, selection=selection, manifest=manifest,
                                  inputs=inputs, run_root=tmp_path / "confirmation")

    def options(registration, call=False):
        return argparse.Namespace(registration=registration, claude_cache=imported,
                                  base_url="http://127.0.0.1:18081/v1", call=call, labels=labels)

    return {"register": register, "options": options, "prime": prime, "calls": calls,
            "source": source, "selection": selection, "manifest": manifest, "inputs": inputs,
            "labels": labels, "items": items, "imported": imported, "ctx": ctx}


@pytest.mark.parametrize("overlap", ["example_id", "scenario_group"])
def test_reject_all_official_ids_and_groups_before_collection(lab, overlap):
    manifest = C._json(lab["manifest"])
    manifest["items"][0][overlap] = "official-example" if overlap == "example_id" else "official-exposed-group"
    _write(lab["manifest"], manifest)
    with pytest.raises(P.ProtocolError, match="exposed"):
        C.register(lab["register"])
    assert lab["calls"]["generation"] == 0


def test_registration_requires_documented_independence(lab):
    manifest = C._json(lab["manifest"])
    del manifest["provenance"]["independence_evidence"]
    manifest["provenance_sha256"] = P.canonical_sha256(manifest["provenance"])
    _write(lab["manifest"], manifest)
    with pytest.raises(P.ProtocolError, match="documented"):
        C.register(lab["register"])


@pytest.mark.parametrize("plan", [None, "", {}])
def test_registration_requires_prospective_sampling_and_support_plan(lab, plan):
    manifest = C._json(lab["manifest"])
    if plan is None:
        del manifest["provenance"]["sampling_support_plan"]
    else:
        manifest["provenance"]["sampling_support_plan"] = plan
    manifest["provenance_sha256"] = P.canonical_sha256(manifest["provenance"])
    _write(lab["manifest"], manifest)
    with pytest.raises(P.ProtocolError, match="prospective sampling/support plan"):
        C.register(lab["register"])
    assert lab["calls"]["generation"] == 0


def test_registration_rejects_one_group_without_opening_labels(lab):
    manifest = C._json(lab["manifest"])
    rows = [json.loads(line) for line in lab["inputs"].read_text().splitlines()]
    for row, member in zip(rows, manifest["items"], strict=True):
        row["scenario_group"] = member["scenario_group"] = "one-fresh-group"
    lab["inputs"].write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest["inputs_sha256"] = P.sha256_file(lab["inputs"])
    _write(lab["manifest"], manifest)
    lab["labels"].unlink()  # Registration cannot need the sealed label file.
    with pytest.raises(P.ProtocolError, match="at least two independent scenario groups"):
        C.register(lab["register"])
    assert lab["calls"]["generation"] == 0


def test_same_selection_cannot_register_a_second_contract_by_renaming_lockbox(lab):
    registration = C.register(lab["register"])
    original = registration.read_bytes()
    manifest = C._json(lab["manifest"])
    manifest["lockbox_id"] = "renamed-same-data-lockbox"
    _write(lab["manifest"], manifest)
    with pytest.raises(P.ProtocolError, match="already bound to a different lockbox"):
        C.register(lab["register"])
    assert registration.read_bytes() == original
    assert list(lab["register"].run_root.rglob("registration.json")) == [registration]
    assert lab["calls"]["generation"] == 0


def test_registration_freezes_full_label_free_input_before_inference(lab):
    registration = C.register(lab["register"])
    record = C._json(registration)
    assert record["input_bytes_utf8"].encode() == lab["inputs"].read_bytes()
    assert record["required_arms"] == ["symbolic", "standalone:qwen"]
    assert C.register(lab["register"]) == registration
    assert lab["calls"]["generation"] == 0
    row = json.loads(lab["inputs"].read_text().splitlines()[0])
    row["risk_severity"] = 1
    raw = (json.dumps(row) + "\n").encode()
    manifest = C._json(lab["manifest"])
    manifest["inputs_sha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(P.ProtocolError, match="only nonempty"):
        C._inputs(raw, manifest)


def test_missing_coverage_never_opens_labels_or_calls_claude(lab, monkeypatch):
    registration = C.register(lab["register"])
    args = lab["options"](registration)
    original_read = Path.read_bytes

    def guarded(path):
        if path == lab["labels"]:
            pytest.fail("labels opened before complete coverage")
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    with pytest.raises(P.ProtocolError, match="coverage incomplete"):
        C.collect(args)
    with pytest.raises(P.ProtocolError, match="complete collected predictions"):
        C.finalize(args)
    lab["prime"]()
    with pytest.raises(P.ProtocolError, match="coverage incomplete"):
        C.collect(args)
    assert lab["calls"]["generation"] == 0
    assert not (registration.parent / "predictions.json").exists()


@pytest.mark.parametrize("usage", [
    None,
    "invalid metadata",
    {"backend": "claude-code"},
    {"model": L.MODEL},
    {"model": "different-model", "backend": "claude-code"},
    {"model": L.MODEL, "backend": "different-backend"},
])
def test_claude_import_requires_explicit_matching_model_and_backend(lab, usage):
    registration = C.register(lab["register"])
    lab["prime"]()
    path = C._claude_path(lab["imported"], lab["items"][0], lab["ctx"]["frozen"])
    record = C._json(path)
    if usage is None:
        del record["_usage"]
    else:
        record["_usage"] = usage
    _write(path, record)
    with pytest.raises(P.ProtocolError, match="explicit model and backend"):
        C.collect(lab["options"](registration, call=True))
    assert lab["calls"]["generation"] == 0
    assert not (registration.parent / "predictions.json").exists()


def test_interrupted_collection_resumes_pinned_outputs_and_finalizes_once(lab, monkeypatch):
    registration = C.register(lab["register"])
    lab["prime"]()
    imported_before = {p.name: P.sha256_file(p) for p in lab["imported"].glob("*.json")}
    lab["calls"]["interrupt_once"] = True
    args = lab["options"](registration, call=True)
    with pytest.raises(KeyboardInterrupt, match="synthetic"):
        C.collect(args)
    cache = registration.parent / "local/qwen/cache"
    first = {p.name: P.sha256_file(p) for p in cache.glob("*.json")}
    assert len(first) == 1
    C.collect(args)
    assert lab["calls"]["generation"] == 7  # six completed outputs and one interrupted attempt
    assert all(P.sha256_file(cache / name) == value for name, value in first.items())
    assert len(list((cache / ".attempts").glob("*.json"))) == 7
    assert {p.name: P.sha256_file(p) for p in lab["imported"].glob("*.json")} == imported_before
    final = C.finalize(args)
    result = C._json(final)
    assert result["status"] == "finalized"
    assert result["metrics"]["n_items"] == 6 and result["metrics"]["n_groups"] == 3
    assert set(result["metrics"]["configs"]) == {"symbolic", "standalone:qwen"}
    assert result["metrics"]["primary"]["resamples"] == 5000
    assert result["metrics"]["primary"]["seed"] == 2027
    original_read = Path.read_bytes

    def guarded(path):
        if path == lab["labels"]:
            pytest.fail("finalized run read labels again")
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    with pytest.raises(P.ProtocolError, match="finalized"):
        C.finalize(args)
    with pytest.raises(P.ProtocolError, match="finalized"):
        C.collect(args)


@pytest.mark.parametrize("drift", ["source", "selection", "registration", "import", "local-cache", "context-audit", "lockbox-index"])
def test_drift_is_rejected_before_label_access(lab, monkeypatch, drift):
    registration = C.register(lab["register"])
    lab["prime"]()
    args = lab["options"](registration, call=True)
    C.collect(args)
    if drift == "source":
        lab["source"].write_text("# changed source\n")
    elif drift == "selection":
        lab["selection"].write_text(lab["selection"].read_text() + " ")
    elif drift == "registration":
        doc = C._json(registration)
        doc["input_bytes_utf8"] += "\n"
        _write(registration, doc)
    elif drift == "context-audit":
        path = registration.parent / "local-context-audit.json"
        path.write_text(path.read_text() + " ")
    elif drift == "lockbox-index":
        record = C._json(registration)
        path = C._binding_directory(lab["register"].run_root, record) / "binding.json"
        path.unlink()
    else:
        directory = lab["imported"] if drift == "import" else registration.parent / "local/qwen/cache"
        path = next(directory.glob("*.json"))
        path.write_text(path.read_text() + " ")
    original_read = Path.read_bytes

    def guarded(path):
        if path == lab["labels"]:
            pytest.fail("drifted confirmation opened labels")
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    with pytest.raises(P.ProtocolError):
        C.finalize(args)


@pytest.mark.parametrize("arm", ["symbolic", "avg:qwen", "xverify:qwen"])
def test_fixed_selected_arm_is_carried_into_confirmation(lab, arm):
    selection = C._json(lab["selection"])
    refit = [.02, .5] if arm.startswith("xverify") else None
    selection.update(selected=arm, selected_refit=refit)
    selection["selection_scores"] = {"symbolic": {"score": .5, "calls_per_item": 1.}}
    if arm != "symbolic":
        selection["selection_scores"][arm] = {"score": .7, "calls_per_item": 2.}
        if refit:
            selection["selection_scores"][arm]["refit_all"] = refit
    _write(lab["selection"], selection)
    manifest = C._json(lab["manifest"])
    manifest["selection_sha256"] = P.sha256_file(lab["selection"])
    _write(lab["manifest"], manifest)
    registration = C.register(lab["register"])
    lab["prime"]()
    args = lab["options"](registration, call=True)
    predictions = C._json(C.collect(args))
    assert set(predictions["predictions"]) == {"symbolic", arm}
    final = C._json(C.finalize(args))
    assert final["metrics"]["selected"] == arm
    if arm == "symbolic":
        assert lab["calls"]["generation"] == 0
        assert not final["metrics"]["primary"]["criterion_met"]
        assert final["metrics"]["primary"]["delta_macro_f1"] == 0


def test_reference_bytes_are_bound_and_cannot_be_replaced(lab):
    registration = C.register(lab["register"])
    lab["prime"]()
    args = lab["options"](registration, call=True)
    C.collect(args)
    lab["labels"].write_text(lab["labels"].read_text() + " ")
    with pytest.raises(P.ProtocolError, match="sealed digest"):
        C.finalize(args)
    assert not (registration.parent / "confirmation-final.json").exists()
