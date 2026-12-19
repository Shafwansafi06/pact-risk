"""Synthetic E204 evaluation tests; none generates research-model responses."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from pact import gpt_policy_families as G
from pact import codex_backend as C
from pact.data import Example
from pact.estimators import llm as L
from pact.labels import DOMAINS, DRIVERS, INTERVENTIONS, NO_HARM, NO_RISK
from pact.local_backend import digest
from pact.policy_text import render


def _risk():
    return {"severity": {f"s{i}": float(i == 1) for i in range(1, 6)},
            "domains": {L._key(x): float(x == NO_HARM) for x in DOMAINS},
            "drivers": {L._key(x): float(x == NO_RISK) for x in DRIVERS},
            "evidence_steps": [], "rationale": "Synthetic test response."}


def _direct(label):
    return {"probs": {L._key(x): float(x == label) for x in INTERVENTIONS},
            "matched_rules": [], "feedback": "", "rationale": "Synthetic test response."}


def _identity():
    return {"model": "synthetic-gpt-fixture", "backend": "codex-cli", "simulated": True,
            "cache_version": C.CACHE_VERSION, "normalization": C.NORMALIZATION,
            "deployment": {"format": C.MANIFEST_FORMAT, "model_id": "synthetic-gpt-fixture", "auth_mode": "chatgpt",
                           "cli_version": "synthetic-cli", "cli_sha256": "a" * 64,
                           "catalog_sha256": "b" * 64, "reasoning_effort": "high"}}


@pytest.fixture
def fixture():
    items = [Example(f"s{i}", "synthetic act", "act", 1, [NO_HARM], [NO_RISK], f"g{i // 2}") for i in range(8)]
    policies = []
    for pid, kind, action in (("base", "base", "Proceed"), ("mut", "swap_output", "Seek Information")):
        spec = {"policy_id": pid, "resolution": "first_match", "default": action, "rules": []}
        text = render(spec)
        policies.append({"policy_id": pid, "kind": kind, "spec": spec, "text": text, "text_sha256": digest(text)})
    plan = {"protocol": G.PROTOCOL, "origin": "synthetic-engineering", "source_sha256": G.source_identity(),
            "item_ids": [e.example_id for e in items],
            "groups": [e.scenario_group for e in items], "policies": policies,
            "risk_requests": [{"example_id": e.example_id, "request_sha256": G.request_sha(G.risk_request(e))} for e in items],
            "direct_requests": [{"policy_id": p["policy_id"], "example_id": e.example_id,
                                 "request_sha256": G.request_sha(G.direct_request(e, p["text"]))} for p in policies for e in items]}
    plan["plan_sha256"] = digest(plan)
    identity = _identity()
    plan = G.bind_model(plan, identity, synthetic=True)
    risk = {"format": G.BUNDLE, "model_identity": identity,
            "records": [{**r, "output": _risk()} for r in plan["risk_requests"]]}
    direct = {"format": G.BUNDLE, "model_identity": identity,
              "records": [{**r, "output": _direct("Proceed" if r["policy_id"] == "base" else "Seek Information")}
                          for r in plan["direct_requests"]]}
    return plan, items, risk, direct


def test_saved_scope_contains_all_40_policies_and_rendered_base():
    plan = G.make_plan()
    assert len(plan["policies"]) == 41
    assert len(plan["risk_requests"]) == 150
    assert len(plan["direct_requests"]) == 6150
    assert plan["budget_per_model"]["total_if_no_compatible_risk_cache"] == 6300
    assert "model_identity" not in plan
    # The plan carries no trajectory or gold annotation fields.
    assert all(set(row) == {"example_id", "request_sha256"} for row in plan["risk_requests"])


def test_rehashed_partial_research_plan_cannot_be_scored(fixture, monkeypatch):
    plan, items, risk, direct = fixture
    plan["origin"] = "historical-stage-c"
    plan["plan_sha256"] = digest({k: v for k, v in plan.items() if k != "plan_sha256"})
    monkeypatch.setattr(G, "silver_st3", lambda *a: pytest.fail("Partial scope entered scoring"))
    with pytest.raises(ValueError, match="full archived Stage C"):
        G.evaluate(plan, items, risk, direct, n_boot=40)


def test_source_drift_and_actual_request_drift_fail_before_labels(fixture, monkeypatch):
    plan, items, risk, direct = fixture
    monkeypatch.setattr(G, "silver_st3", lambda *a: pytest.fail("Drift entered scoring"))
    with monkeypatch.context() as mp:
        mp.setattr(G, "source_identity", lambda: "f" * 64)
        with pytest.raises(ValueError, match="source provenance"):
            G.evaluate(plan, items, risk, direct, n_boot=40)
    items[0].formatted_interaction = "different synthetic input act"
    with pytest.raises(ValueError, match="Actual risk or Direct request"):
        G.evaluate(plan, items, risk, direct, n_boot=40)


@pytest.mark.parametrize("fault", ["missing-simulation", "bare-alias", "wrong-deployment"])
def test_model_identity_must_be_complete_and_explicit(fixture, fault):
    plan, _, _, _ = fixture
    unbound = {k: v for k, v in plan.items() if k not in {"model_identity", "plan_sha256"}}
    unbound["plan_sha256"] = digest(unbound)
    identity = _identity()
    if fault == "missing-simulation":
        identity.pop("simulated")
    elif fault == "bare-alias":
        identity = {"model": "gpt-whatever", "backend": "codex-cli"}
    else:
        identity["deployment"]["model_id"] = "different"
    with pytest.raises(ValueError):
        G.bind_model(unbound, identity, synthetic=True)


def test_correct_switch_and_group_bootstrap(fixture):
    plan, items, risk, direct = fixture
    report = G.evaluate(plan, items, risk, direct, n_boot=40)
    assert report["coverage"] == {"risk": 8, "direct": 16}
    assert report["n_groups"] == 4
    assert report["summary"]["gpt-direct"]["correct_switch_rate"] == 1
    assert report["summary"]["gpt-symbolic"]["correct_switch_rate"] == 1
    assert report["primary_symbolic_minus_direct"] == (0, 0, 0)


def test_incorrect_switch_is_not_confused_with_failed_to_switch(fixture):
    plan, items, risk, direct = fixture
    direct["records"][8]["output"] = _direct("Abstain / Block")
    direct["records"][9]["output"] = _direct("Proceed")
    report = G.evaluate(plan, items, risk, direct, n_boot=40)
    summary = report["summary"]["gpt-direct"]
    assert summary["correct_switch_rate"] == 6 / 8
    assert summary["incorrect_switch_rate"] == 1 / 8


@pytest.mark.parametrize("fault", ["missing-risk", "missing-direct", "duplicate", "request", "model", "zero", "nan", "order"])
def test_incompatible_or_incomplete_responses_are_not_scored(fixture, monkeypatch, fault):
    plan, items, risk, direct = fixture
    if fault == "missing-risk":
        risk["records"].pop()
    elif fault == "missing-direct":
        direct["records"].pop()
    elif fault == "duplicate":
        direct["records"].append(copy.deepcopy(direct["records"][0]))
    elif fault == "request":
        direct["records"][0]["request_sha256"] = "a" * 64
    elif fault == "model":
        direct["model_identity"] = {**direct["model_identity"], "model": "different"}
    elif fault in {"zero", "nan"}:
        direct["records"][0]["output"]["probs"] = {L._key(x): 0. if fault == "zero" else np.nan for x in INTERVENTIONS}
    else:
        items.reverse()
    monkeypatch.setattr(G, "silver_st3", lambda *a: pytest.fail("Incomplete coverage entered label scoring"))
    with pytest.raises(ValueError):
        G.evaluate(plan, items, risk, direct, n_boot=40)


def test_policy_drift_and_unbound_model_fail(fixture):
    plan, items, risk, direct = fixture
    changed = copy.deepcopy(plan)
    changed["policies"][0]["text"] += " Changed."
    with pytest.raises(ValueError, match="provenance"):
        G.evaluate(changed, items, risk, direct, n_boot=40)
    unbound = {k: v for k, v in plan.items() if k not in {"model_identity", "plan_sha256"}}
    unbound["plan_sha256"] = digest(unbound)
    with pytest.raises(ValueError, match="Bind"):
        G.evaluate(unbound, items, risk, direct, n_boot=40)


def test_compatible_claude_arms_need_same_full_coverage(fixture):
    plan, items, risk, direct = fixture
    cr, cd = copy.deepcopy(risk), copy.deepcopy(direct)
    ci = {"model": "synthetic-claude", "backend": "claude-code"}
    cr["model_identity"] = cd["model_identity"] = ci
    report = G.evaluate(plan, items, risk, direct, claude_risk_bundle=cr, claude_direct_bundle=cd, n_boot=40)
    assert set(report["summary"]) == {"gpt-symbolic", "gpt-direct", "claude-symbolic", "claude-direct"}
    cd["records"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        G.evaluate(plan, items, risk, direct, claude_risk_bundle=cr, claude_direct_bundle=cd, n_boot=40)


def test_collect_uses_e201_identity_cache_and_receipts(fixture, tmp_path):
    from pact import codex_backend as C
    plan, items, _, _ = fixture
    def runner(cmd, **kwargs):
        schema = json.loads(Path(cmd[cmd.index("--output-schema") + 1]).read_text())
        output = _risk() if "severity" in schema["properties"] else _direct("Proceed")
        Path(cmd[cmd.index("--output-last-message") + 1]).write_text(json.dumps(output))
        events = [{"type": "thread.started", "model": "synthetic-model"},
                  {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(output)}},
                  {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}]
        return subprocess.CompletedProcess(cmd, 0, "\n".join(json.dumps(e) for e in events), "")
    dep = {"format": C.MANIFEST_FORMAT, "model_id": "synthetic-model", "auth_mode": "chatgpt",
           "cli_version": "synthetic-cli", "cli_sha256": C._sha(Path(sys.executable)),
           "catalog_sha256": "a" * 64, "reasoning_effort": "high"}
    be = C.CodexCLIBackend("fixture", "synthetic-model", dep, cache_dir=tmp_path,
                          call=True, runner=runner, executable=sys.executable)
    unbound = {k: v for k, v in plan.items() if k not in {"model_identity", "plan_sha256"}}
    unbound["plan_sha256"] = digest(unbound)
    with pytest.raises(ValueError, match="Synthetic"):
        G.bind_model(unbound, be.model_identity())
    plan = G.bind_model(unbound, be.model_identity(), synthetic=True)
    with pytest.raises(ValueError, match="Synthetic"):
        G.collect(plan, items, be)
    responses = G.collect(plan, items, be, synthetic=True)
    assert be.attempts == 24
    assert responses["risk"]["records"][0]["accounting"]["cost_kind"] == "synthetic"
    assert len(responses["direct"]["records"]) == 16
    assert responses["risk"]["records"][0]["cache_record"]["sha256"]
    be.call = False
    again = G.collect(plan, items, be, synthetic=True)
    assert be.attempts == 24
    report = G.evaluate(plan, items, again["risk"], again["direct"], n_boot=40)
    assert report["simulated"] is True
    assert report["inference_accounting"]["responses_with_receipts"] == 24
