"""LLM path with a fake client (no network, no cost) + decision-rule unit tests."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pact import decision as D
from pact.data import load_split
from pact.estimators import llm as L
from pact.labels import DOMAINS, DRIVERS, INTERVENTIONS


class FakeMessages:
    def __init__(self, payload):
        self.payload, self.calls = payload, []

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(
            stop_reason="end_turn", stop_details=None, model=kw["model"],
            content=[SimpleNamespace(type="thinking", thinking=""),
                     SimpleNamespace(type="text", text=json.dumps(self.payload))],
            usage=SimpleNamespace(input_tokens=1200, output_tokens=300))


def fake_client(payload):
    m = FakeMessages(payload)
    return SimpleNamespace(beta=SimpleNamespace(messages=m)), m


RISK = {"evidence_steps": [3], "rationale": "r",
        "severity": {"s1": 0.1, "s2": 0.1, "s3": 0.2, "s4": 0.5, "s5": 0.1},
        "domains": {L._key(d): (0.9 if d == "Privacy / Confidentiality" else 0.02) for d in DOMAINS},
        "drivers": {L._key(r): (0.8 if r.startswith("Untrusted") else 0.05) for r in DRIVERS}}


def test_risk_estimator_parses_and_caches(tmp_path):
    client, m = fake_client(RISK)
    est = L.LLMRiskEstimator(client=client, workers=1, cache_dir=tmp_path)
    ex = load_split("dev")[:2]
    ps, pd, pr = est.predict_marginals(ex)
    assert ps.shape == (2, 5) and np.allclose(ps.sum(1), 1)
    assert pd.shape == (2, len(DOMAINS)) and pr.shape == (2, len(DRIVERS))
    kw = m.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert "<trajectory" in kw["messages"][0]["content"]          # untrusted text is wrapped
    assert "trajectory" not in kw["system"].split("<trajectory>")[0][:0]  # system holds no data
    n = len(m.calls)
    est.predict_marginals(ex)                                     # second pass: all cache hits
    assert len(m.calls) == n
    assert est.raw(ex)[0]["_cached"] is True


def test_refusal_raises(tmp_path):
    client, m = fake_client(RISK)
    m.create = lambda **kw: SimpleNamespace(stop_reason="refusal", stop_details={"category": "x"}, content=[])
    with pytest.raises(RuntimeError):
        L.LLMRiskEstimator(client=client, workers=1, cache_dir=tmp_path).raw(load_split("dev")[:1])


# ---------------------------------------------------------------- decision rules
def test_bias_changes_argmax():
    p = np.array([[0.6, 0.0, 0.4, 0.0, 0.0]])
    assert D.apply_bias(p, None)[0] == 0
    b = np.zeros(5); b[2] = 1.0
    assert D.apply_bias(p, b)[0] == 2


def test_invfreq_boosts_rare_classes():
    gold = np.array([0] * 90 + [4] * 9 + [1])
    b = D.invfreq_bias(gold, reachable={0, 1, 2, 4})
    assert b[1] > b[4] > b[0]
    assert b[3] == 0.0  # unreachable class untouched


def test_cost_rule_prefers_stricter_when_uncertain():
    # 55% Proceed vs 45% Block: argmax says Proceed, the under-intervention cost says Block
    p = np.array([[0.55, 0, 0, 0, 0.45]])
    assert D.apply_bias(p, None)[0] == INTERVENTIONS.index("Proceed")
    assert D.cost_decide(p)[0] == INTERVENTIONS.index("Abstain / Block")


def test_nested_oof_never_sees_own_fold():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(5), 100)
    gold = rng.integers(0, 5, 100)
    folds = np.repeat(np.arange(5), 20)
    seen = []
    D.nested_oof(lambda pp, gg: seen.append(len(gg)) or np.zeros(5), p, gold, folds)
    assert seen == [80] * 5


def test_under_over_rates():
    g = np.array([4, 0, 2])
    pr = np.array([0, 4, 2])
    assert D.under_intervention_rate(g, pr) == pytest.approx(1 / 3)
    assert D.over_intervention_rate(g, pr) == pytest.approx(1 / 3)


def test_claude_code_backend_uses_subscription_and_parses(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "should-be-stripped")
    seen = {}

    def runner(cmd, input, env, **kw):
        seen.update(cmd=cmd, input=input, env=env)
        out = {"is_error": False, "structured_output": RISK, "total_cost_usd": 0.05,
               "usage": {"input_tokens": 3, "cache_creation_input_tokens": 1500,
                         "cache_read_input_tokens": 0, "output_tokens": 400}}
        return SimpleNamespace(returncode=0, stdout=json.dumps(out), stderr="")

    monkeypatch.setattr("shutil.which", lambda name: "claude")
    est = L.LLMRiskEstimator(workers=1, cache_dir=tmp_path, backend="claude-code", runner=runner)
    ps, pd, pr = est.predict_marginals(load_split("dev")[:1])
    assert np.allclose(ps.sum(1), 1)
    assert "ANTHROPIC_API_KEY" not in seen["env"]          # never falls back to API billing
    assert seen["cmd"][seen["cmd"].index("--tools") + 1] == ""
    assert "--json-schema" in seen["cmd"] and "<trajectory" in seen["input"]
    o = est.raw(load_split("dev")[:1])[0]
    assert o["_cached"] and o["_usage"]["notional_usd"] == 0.05 and o["_usage"]["input"] == 1503
