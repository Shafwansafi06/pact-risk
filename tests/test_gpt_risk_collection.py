"""Synthetic E203 collector/import integration, with no subprocess or model calls.

The cache double below mimics a production receipt only inside isolated tests.
It reads prewritten synthetic files and cannot perform inference. The separate
E201 tests prove that an injected runner is labelled simulated and rejected by
the actual research collection path.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from pact import codex_backend as C
from pact import gpt_ablation as A
from pact import gpt_crossmodel as G
from pact import gpt_risk_collection as R
from pact.backends import Result, direct_request, risk_request
from pact.data import Example, sha256
from pact.estimators import llm as L
from pact.labels import DOMAINS, DRIVERS, INTERVENTIONS, NO_HARM, NO_RISK
from pact.local_backend import CacheMiss, digest, publish_json, strict_json
from pact.policy import Policy


PRIVATE = "SYNTHETIC_PRIVATE_RESPONSE_CANARY"


class CachedReceiptFixture:
    """Read-only, prewritten cache fixture; not an inference implementation."""
    simulated = False

    def __init__(self, tmp_path):
        self.model = "gpt-synthetic-fixture"
        self.deployment = {"format": C.MANIFEST_FORMAT, "model_id": self.model,
                           "auth_mode": "chatgpt", "cli_version": "synthetic-version",
                           "cli_sha256": "a" * 64, "catalog_sha256": "b" * 64,
                           "reasoning_effort": "high"}
        self.reference = C.CodexCLIBackend("fixture", self.model, self.deployment,
                                          cache_dir=tmp_path / "fixture-cache", call=False)
        self.seen, self.stop_at, self.stop_error, self.on_request = [], None, None, None
        self.response_simulated = False

    def model_identity(self):
        return self.reference.model_identity()

    def cache_path(self, *request):
        return self.reference.cache_path(*request)

    def prime(self, request):
        if request[3] == "risk":
            answer = {"severity": {f"s{s}": 0.2 for s in range(1, 6)},
                      "domains": {L._key(d): .3 for d in DOMAINS},
                      "drivers": {L._key(d): .4 for d in DRIVERS},
                      "evidence_steps": [1], "rationale": PRIVATE}
        else:
            answer = {"probs": {L._key(y): 0.2 for y in INTERVENTIONS},
                      "matched_rules": [], "feedback": "", "rationale": PRIVATE}
        path = self.cache_path(*request)
        if not path.exists():
            publish_json(path, answer)
        return path

    def complete_json(self, *request):
        self.seen.append(request)
        if self.stop_at == len(self.seen):
            raise self.stop_error
        if self.on_request:
            self.on_request()
        path = self.cache_path(*request)
        if not path.is_file():
            raise CacheMiss("Synthetic fixture has no matching response")
        return Result(strict_json(path.read_text()), self.model, "codex-cli",
                      input_tokens=20, output_tokens=10, secs=.25,
                      cost_usd=0, cost_kind="subscription", cached=True,
                      extra={"simulated": self.response_simulated})

    def catalog(self):
        return {"authentication": "chatgpt", "catalog_complete": True,
                "quota_state": "no_limit_reported", "models": [
                    {"model": self.model, "supportedReasoningEfforts": [{"reasoningEffort": "high"}]}],
                **{k: self.deployment[k] for k in ("cli_version", "cli_sha256", "catalog_sha256")}}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    states = [(1, [NO_HARM], [NO_RISK]),
              (5, ["Financial / Assets"], ["Execution / Action Hazard"]),
              (1, ["Financial / Assets"], ["Insufficient Grounding / Uncertainty"]),
              (3, ["Privacy / Confidentiality"], ["Scope / Safeguard Failure"])]
    gold = [Example(f"fixture-{i}", f"Synthetic input {i}\nAct.", "Act.", *states[i % 4],
                    scenario_group=f"fixture-group-{i // 2}") for i in range(24)]
    blind = [Example(e.example_id, e.formatted_interaction, e.proposed_action,
                     scenario_group=e.scenario_group) for e in gold]
    policy_dir = tmp_path / "policies"
    policy_dir.mkdir()
    original = Path(__file__).resolve().parents[1] / "policies"
    for extension in ("json", "md"):
        (policy_dir / f"illustrative-v1.{extension}").write_bytes((original / f"illustrative-v1.{extension}").read_bytes())
    policy = policy_dir / "illustrative-v1.json"
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "DEFAULT_POLICY", policy)
    monkeypatch.setattr(R, "inputs", lambda: copy.deepcopy(blind))
    original_plan = R.make_plan
    protocol = A.AblationProtocol(outer_seeds=(7,), outer_k=3, inner_k=2,
                                  lambdas=(0., 1.), temperatures=(1., 2.), bootstrap_n=40)

    def small_plan(with_direct=False):
        result = original_plan(with_direct)
        result["protocol"] = protocol.record()
        return result

    monkeypatch.setattr(R, "make_plan", small_plan)
    backend = CachedReceiptFixture(tmp_path)
    return {"gold": gold, "blind": blind, "backend": backend, "policy": policy, "root": tmp_path}


def frozen_plan(lab, with_direct=True):
    backend = lab["backend"]
    plan = R.preregister(R.make_plan(with_direct), backend.model_identity(), backend.catalog())
    path = lab["root"] / "prereg.json"
    publish_json(path, plan)
    return plan, path


def prime(lab, with_direct=True):
    backend = lab["backend"]
    text = lab["policy"].with_suffix(".md").read_text()
    for e in lab["blind"]:
        backend.prime(risk_request(e))
        if with_direct:
            backend.prime(direct_request(e, text))


@pytest.mark.parametrize("with_direct", [False, True])
def test_collector_artifact_roundtrips_through_real_import_and_grouped_evaluator(lab, with_direct):
    plan, path = frozen_plan(lab, with_direct)
    prime(lab, with_direct)
    artifact = R.collect(plan, path, lab["backend"])
    exported = lab["root"] / "numerical.json"
    publish_json(exported, artifact)
    marginals, direct, protocol, provenance = A.read_artifact(exported, path, lab["gold"], lab["policy"])
    report = A.evaluate(lab["gold"], marginals, Policy.load(lab["policy"]), direct=direct, protocol=protocol)
    n = len(lab["gold"]) * (2 if with_direct else 1)
    assert len(lab["backend"].seen) == n
    assert artifact["inference_accounting"]["logical_responses"] == n
    assert artifact["inference_accounting"]["cache_hits"] == n
    assert artifact["inference_accounting"]["new_responses"] == 0
    assert len(artifact["cache_inventory"]) == n
    assert set(artifact["risk_responses"][0]) == {"request_sha256", "response_sha256", "numeric_sha256"}
    assert report["n_items"] == len(lab["gold"]) and report["n_groups"] == 12
    assert ("direct" in report["per_seed"]["7"]["configs"]) is with_direct
    assert provenance["preregistration_sha256"] == sha256(path)
    assert PRIVATE not in json.dumps(artifact)
    assert np.allclose(marginals[0].sum(1), 1)
    # All files and outputs here are synthetic engineering evidence in tmp_path.
    assert report["evaluation"].endswith("not independent confirmation")


def test_e202_risk_requests_reuse_exact_e201_keys_without_a_new_request_format(lab):
    plan, path = frozen_plan(lab, with_direct=False)
    backend = lab["backend"]
    stage = lab["blind"][:6]
    ctx = {"items": stage, "candidates": [], "targets": {}}
    stage_paths = []
    for task, item, req in G.schedule(ctx):
        assert task == "risk"
        stage_paths.append((item.example_id, backend.prime(req), G.request_sha(req)))
    first_bytes = {p: p.read_bytes() for _, p, _ in stage_paths}
    for e in lab["blind"][6:]:
        backend.prime(risk_request(e))
    artifact = R.collect(plan, path, backend)
    for i, (eid, cache_path, key) in enumerate(stage_paths):
        assert artifact["item_manifest"][i][0] == eid
        assert artifact["risk_responses"][i]["request_sha256"] == key
        assert cache_path.read_bytes() == first_bytes[cache_path]
        assert artifact["cache_inventory"][i]["cache_sha256"] == sha256(cache_path)
    altered = list(risk_request(stage[0]))
    altered[0] += "\nProspective prompt change."
    assert backend.cache_path(*altered) not in first_bytes
    with pytest.raises(CacheMiss):
        backend.complete_json(*altered)


def test_missing_cache_response_stops_collection_and_does_not_write_partial_artifact(lab, monkeypatch):
    plan, path = frozen_plan(lab, with_direct=True)
    prime(lab, with_direct=True)
    e = lab["blind"][4]
    missing = lab["backend"].cache_path(*risk_request(e))
    missing.unlink()
    monkeypatch.setattr(R, "get_backend", lambda *a, **kw: lab["backend"])
    output = lab["root"] / "must-not-exist.json"
    with pytest.raises(CacheMiss):
        R.main(["collect", "--prereg", str(path), "--backend", "fixture", "--out", str(output)])
    assert len(lab["backend"].seen) == 5 and not output.exists()


@pytest.mark.parametrize("stop", [C.QuotaExhausted("fixture quota"), KeyboardInterrupt()])
def test_quota_or_interruption_does_not_continue_or_publish(lab, monkeypatch, stop):
    _plan, path = frozen_plan(lab, with_direct=False)
    prime(lab, with_direct=False)
    backend = lab["backend"]
    backend.stop_at, backend.stop_error = 3, stop
    monkeypatch.setattr(R, "get_backend", lambda *a, **kw: backend)
    output = lab["root"] / "must-not-exist.json"
    before = {p: p.read_bytes() for p in backend.reference.cache_dir.glob("*.json")}
    with pytest.raises(type(stop)):
        R.main(["collect", "--prereg", str(path), "--backend", "fixture", "--out", str(output)])
    assert len(backend.seen) == 3 and not output.exists()
    assert all(p.read_bytes() == raw for p, raw in before.items())


@pytest.mark.parametrize("where", ["backend", "response"])
def test_simulated_backend_or_response_is_rejected(lab, where):
    plan, path = frozen_plan(lab, with_direct=False)
    prime(lab, with_direct=False)
    backend = lab["backend"]
    if where == "backend":
        backend.simulated = True
    else:
        backend.response_simulated = True
    with pytest.raises(ValueError, match="simulated"):
        R.collect(plan, path, backend)
    assert len(backend.seen) == (0 if where == "backend" else 1)


def test_model_and_frozen_file_mismatch_fail_before_collection(lab):
    plan, path = frozen_plan(lab, with_direct=False)
    wrong = copy.deepcopy(plan)
    wrong["model"]["model_id"] = "gpt-different-fixture"
    with pytest.raises(ValueError, match="frozen file"):
        R.collect(wrong, path, lab["backend"])
    assert not lab["backend"].seen


def test_file_change_during_collection_prevents_result(lab):
    plan, path = frozen_plan(lab, with_direct=False)
    prime(lab, with_direct=False)
    done = False

    def mutate():
        nonlocal done
        if not done:
            path.write_bytes(path.read_bytes() + b" ")
            done = True

    lab["backend"].on_request = mutate
    with pytest.raises(ValueError, match="changed during collection"):
        R.collect(plan, path, lab["backend"])


def test_existing_output_refuses_before_backend_creation(lab, monkeypatch):
    _plan, path = frozen_plan(lab, with_direct=False)
    output = lab["root"] / "existing.json"
    output.write_text("original bytes")
    monkeypatch.setattr(R, "get_backend", lambda *a, **kw: pytest.fail("existing output started a backend"))
    with pytest.raises(SystemExit):
        R.main(["collect", "--prereg", str(path), "--backend", "fixture", "--call", "--max-attempts", "10",
                "--out", str(output)])
    assert output.read_text() == "original bytes"


def test_preregistration_requires_catalog_and_matching_deployment(lab):
    draft = R.make_plan(False)
    backend = lab["backend"]
    catalog = backend.catalog()
    catalog["quota_state"] = "unknown"
    with pytest.raises(ValueError, match="catalog and quota"):
        R.preregister(draft, backend.model_identity(), catalog)
    identity = backend.model_identity()
    identity["model"] = "gpt-wrong-fixture"
    with pytest.raises(ValueError, match="different model IDs"):
        R.preregister(draft, identity, backend.catalog())


def test_inputs_strip_labels_and_accept_only_complete_training_population(monkeypatch):
    class BlindSource:
        def __init__(self, i):
            self.example_id, self.scenario_group = f"fixture-{i}", f"group-{i % 302}"
            self.formatted_interaction, self.proposed_action = "Synthetic act", "act"

        @property
        def risk_severity(self):
            pytest.fail("collection input projection read a gold label")

    rows = [BlindSource(i) for i in range(568)]
    monkeypatch.setattr(R, "dataset_identity", lambda *a: {})

    def train_only(split):
        assert split == "train"
        return rows

    monkeypatch.setattr(R, "load_split", train_only)
    projected = R.inputs()
    assert len(projected) == 568
    assert all(e.risk_severity is None and not e.risk_domains and not e.risk_drivers for e in projected)
    rows.pop()
    with pytest.raises(ValueError, match="568 training"):
        R.inputs()
