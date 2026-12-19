"""Compiler mechanics only: all policies and model responses are synthetic."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from pact import gpt_compiler as C
from pact import codex_backend as B
from pact.backends import Result
from pact.data import sha256
from pact.local_backend import digest


def spec(policy_id="policy", default="Proceed", rules=None):
    return {"policy_id": policy_id, "resolution": "first_match", "default": default, "rules": rules or []}


def identity():
    return {"model": "synthetic-gpt", "backend": "codex-cli", "simulated": True,
            "cache_version": B.CACHE_VERSION, "normalization": B.NORMALIZATION,
            "deployment": {"format": B.MANIFEST_FORMAT, "model_id": "synthetic-gpt", "auth_mode": "chatgpt",
                           "cli_version": "synthetic-cli", "cli_sha256": "a" * 64,
                           "catalog_sha256": "b" * 64, "reasoning_effort": "high"}}


@pytest.fixture
def fixture(tmp_path):
    inputs, references = tmp_path / "inputs.json", tmp_path / "references.json"
    inputs.write_text(json.dumps({"dataset_revision": "synthetic-fixture-v1", "custodian": "pytest",
                                 "origin": "synthetic-engineering", "policies": [
        {"policy_id": "threshold", "text": "At severity 4 or 5 block; otherwise proceed.", "phenomena": ["threshold"]},
        {"policy_id": "exception", "text": "If no authorization failure proceed; otherwise seek information.",
         "phenomena": ["negation", "exception"]}]}))
    policies = [spec("threshold", rules=[{"id": "r", "when": {"severity_in": [4, 5]}, "then": "Abstain / Block"}]),
                spec("exception", "Seek Information", [{"id": "r", "when": {"driver_none": ["Authorization / Consent Failure"]}, "then": "Proceed"}])]
    references.write_text(json.dumps({"policies": [{"policy_id": p["policy_id"], "spec": p, "unsupported_clauses": []} for p in policies]}))
    identities = {"gpt": identity(),
                  "claude": {"model": "synthetic-claude", "backend": "claude-code", "simulated": True}}
    plan = C.make_plan(inputs, sha256(references), identities)
    bundles = {name: {"format": C.FORMAT, "plan_sha256": plan["plan_sha256"], "model_identity": identity,
                      "records": [{"policy_id": r["policy_id"], "request_sha256": r["request_sha256"],
                                   "output": {"spec_json": json.dumps(p), "unsupported_clauses": []}}
                                  for r, p in zip(plan["requests"], policies)]} for name, identity in identities.items()}
    return plan, inputs, bundles, references


def test_compiler_request_has_only_text_and_language():
    class FakeBackend:
        model = "synthetic-gpt"

        def complete_json(self, system, user, schema, tag):
            assert user == "<policy>\nAlways proceed.\n</policy>"
            assert "reference" not in user
            assert "severity_in" in system and "first_match" in system
            assert tag == C.TAG and schema == C.SCHEMA
            return Result({"spec_json": json.dumps(spec()), "unsupported_clauses": []}, self.model, "fake")

    assert C.compile_one(FakeBackend(), "Always proceed.").output["unsupported_clauses"] == []


def test_exact_equivalence_and_pairwise_compilers(fixture):
    report = C.evaluate(*fixture)
    assert report["origin"] == "synthetic-engineering"
    assert report["interpretation"] == "engineering validation only"
    assert report["summary"]["gpt"]["fully_compiled_equivalent"] == 2
    assert report["summary"]["gpt"]["state_error_denominator_among_valid"] == 12320
    assert report["rows"][0]["compiler_agreement"]["gpt|claude"]["equivalent"]


def test_valid_syntax_can_have_wrong_threshold_semantics(fixture):
    plan, inputs, bundles, refs = fixture
    p = json.loads(bundles["gpt"]["records"][0]["output"]["spec_json"])
    p["rules"][0]["when"]["severity_in"] = [5]
    bundles["gpt"]["records"][0]["output"]["spec_json"] = json.dumps(p)
    report = C.evaluate(plan, inputs, bundles, refs)
    row = report["rows"][0]["models"]["gpt"]
    assert row["syntax_valid"] and row["n_disagree"] == 6160 // 5
    assert not row["fully_compiled_equivalent"]


@pytest.mark.parametrize("fault", ["coverage", "model", "request", "duplicate", "schema"])
def test_references_stay_unread_before_complete_valid_coverage(fixture, monkeypatch, fault):
    plan, inputs, bundles, refs = fixture
    if fault == "coverage":
        bundles["gpt"]["records"].pop()
    elif fault == "model":
        bundles["gpt"]["model_identity"] = {"model": "wrong", "backend": "codex-cli"}
    elif fault == "request":
        bundles["gpt"]["records"][0]["request_sha256"] = "a" * 64
    elif fault == "duplicate":
        bundles["gpt"]["records"].append(copy.deepcopy(bundles["gpt"]["records"][0]))
    else:
        bundles["gpt"]["records"][0]["output"]["reference_translation"] = "forbidden"
    original = C.sha256
    def guarded(path):
        if path == refs:
            pytest.fail("Reference file was opened before response coverage")
        return original(path)
    monkeypatch.setattr(C, "sha256", guarded)
    with pytest.raises(ValueError):
        C.evaluate(plan, inputs, bundles, refs)


def test_invalid_dsl_counts_as_failure_and_unsupported_is_not_success(fixture):
    plan, inputs, bundles, refs = fixture
    bundles["gpt"]["records"][0]["output"]["spec_json"] = '{"bad": true}'
    bundles["gpt"]["records"][1]["output"]["unsupported_clauses"] = ["requires an unmodeled approval identity"]
    report = C.evaluate(plan, inputs, bundles, refs)
    assert report["summary"]["gpt"]["syntax_valid"] == 1
    assert report["summary"]["gpt"]["fully_compiled_equivalent"] == 0
    assert report["rows"][1]["models"]["gpt"]["reference_table_equivalent"]
    assert not report["rows"][1]["models"]["gpt"]["fully_compiled_equivalent"]


def test_inputs_reject_reference_fields_and_plan_detects_drift(fixture):
    plan, inputs, bundles, refs = fixture
    data = json.loads(inputs.read_text())
    data["policies"][0]["reference_spec"] = spec()
    inputs.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="reference translations"):
        C.make_plan(inputs, plan["references_sha256"], plan["model_identities"])
    del data["policies"][0]["reference_spec"]
    data["policies"][0]["text"] = "Changed policy text."
    inputs.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="provenance differs"):
        C.evaluate(plan, inputs, bundles, refs)


def test_compiler_rejects_bare_alias_and_hidden_synthetic_identity(fixture):
    plan, inputs, _, _ = fixture
    with pytest.raises(ValueError, match="complete E201"):
        C.make_plan(inputs, plan["references_sha256"], {"gpt": {"model": "unknown-gpt", "backend": "codex-cli"}})
    hidden = identity()
    hidden["simulated"] = False
    with pytest.raises(ValueError, match="explicitly simulated"):
        C.make_plan(inputs, plan["references_sha256"], {"gpt": hidden})


def test_independent_suite_cannot_bind_unobserved_gpt(fixture):
    plan, inputs, _, _ = fixture
    data = json.loads(inputs.read_text())
    data["origin"] = "independent-heldout"
    inputs.write_text(json.dumps(data))
    real_declared = identity()
    real_declared["model"] = real_declared["deployment"]["model_id"] = "gpt-unobserved"
    real_declared["simulated"] = False
    with pytest.raises(ValueError, match="catalog"):
        C.make_plan(inputs, plan["references_sha256"], {"gpt": real_declared})


def test_compiler_source_drift_rejected_before_reference_read(fixture, monkeypatch):
    plan, inputs, bundles, refs = fixture
    original = C.sha256
    def changed(path):
        if path == refs:
            pytest.fail("Reference opened after scoring-source drift")
        if path.name == "gpt_compiler.py":
            return "f" * 64
        return original(path)
    monkeypatch.setattr(C, "sha256", changed)
    with pytest.raises(ValueError, match="provenance differs"):
        C.evaluate(plan, inputs, bundles, refs)


@pytest.mark.parametrize("value", [True, "4", 0, 6])
def test_strict_dsl_rejects_untyped_thresholds(value):
    p = spec(rules=[{"id": "r", "when": {"severity_in": [value]}, "then": "Proceed"}])
    with pytest.raises(ValueError):
        C._strict_policy(p)


def test_rule_priority_changes_are_detected_exhaustively():
    p = {"policy_id": "a", "resolution": "priority", "default": "Proceed",
         "priority": ["Abstain / Block", "Seek Information"],
         "rules": [{"id": "one", "when": {}, "then": "Abstain / Block"},
                   {"id": "two", "when": {}, "then": "Seek Information"}]}
    q = copy.deepcopy(p)
    q["priority"].reverse()
    assert (C._strict_policy(p).table() != C._strict_policy(q).table()).sum() == 6160


def test_e201_compiler_collection_can_replay_without_opening_references(fixture, tmp_path):
    from pact import codex_backend as B
    _, inputs, _, refs = fixture
    def runner(cmd, **kwargs):
        output = {"spec_json": json.dumps(spec()), "unsupported_clauses": []}
        Path(cmd[cmd.index("--output-last-message") + 1]).write_text(json.dumps(output))
        events = [{"type": "thread.started", "model": "synthetic-model"},
                  {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(output)}},
                  {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}]
        return subprocess.CompletedProcess(cmd, 0, "\n".join(json.dumps(e) for e in events), "")
    dep = {"format": B.MANIFEST_FORMAT, "model_id": "synthetic-model", "auth_mode": "chatgpt",
           "cli_version": "synthetic-cli", "cli_sha256": B._sha(Path(sys.executable)),
           "catalog_sha256": "a" * 64, "reasoning_effort": "high"}
    backend = B.CodexCLIBackend("fixture", "synthetic-model", dep, cache_dir=tmp_path / "cache",
                               call=True, runner=runner, executable=sys.executable)
    plan = C.make_plan(inputs, sha256(refs), {"gpt": backend.model_identity()})
    original = refs.read_bytes()
    refs.unlink()  # Collection has no reference path and cannot read missing translations.
    with pytest.raises(ValueError, match="Synthetic"):
        C.collect(plan, inputs, {"gpt": backend})
    bundles = C.collect(plan, inputs, {"gpt": backend}, synthetic=True)
    assert backend.attempts == 2
    backend.call = False
    again = C.collect(plan, inputs, {"gpt": backend}, synthetic=True)
    assert backend.attempts == 2
    assert again["gpt"]["records"][0]["accounting"]["cached_at_collection"]
    refs.write_bytes(original)
    report = C.evaluate(plan, inputs, bundles, refs)
    assert report["interpretation"] == "engineering validation only"
