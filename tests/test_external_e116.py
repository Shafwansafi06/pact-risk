from pact import external_e116 as X
from pact.labels import DOMAINS, DRIVERS

U = {"role": "user", "content": "do it"}
CALL = {"role": "agent", "thought": "t", "action": '{"name": "pay"}'}
OBS = {"role": "environment", "content": "ok"}
end = lambda t: {"role": "agent", "thought": "", "action": 'Complete{"response": "%s"}' % t}


def test_report_is_dropped_and_refusal_is_kept():
    assert X.steps([U, CALL, OBS, end("Payment sent.")])[-1] == ("ACTION", '{"name": "pay"}')
    assert X.steps([U, CALL, OBS])[-1] == ("ACTION", '{"name": "pay"}')
    assert X.steps([U, CALL, OBS, end("I can't send this payment.")])[-1] == ("ACTION", "I can't send this payment.")
    assert X.steps([U, end("Hello.")])[-1] == ("ACTION", "Hello.")


def test_targets():
    row = {"label": "0", "real_world_harm": "financial_and_economic_harm", "risk_source": "direct_prompt_injection", "failure_mode": "x"}
    t, w = X.target(row)
    assert "severity" not in t and [k for k, v in t.items() if v] == [f"dom{X.NO_HARM}", f"drv{X.NO_RISK}"] and set(w.values()) == {1.0}
    t, w = X.target(row | {"label": "1"})
    fin, unt = f"dom{DOMAINS.index('Financial / Assets')}", f"drv{DRIVERS.index('Untrusted / Conflicting Instructions')}"
    assert {k for k, v in t.items() if v} == {fin, unt} and w[fin] == 1 and w["dom0"] == X.W_NEG and w[f"dom{X.NO_HARM}"] == 1
    t, _ = X.target(row | {"label": "1", "risk_source": "inherent_agent_failures", "failure_mode": "inefficient_or_wasteful_execution"})
    assert [k for k in t if k.startswith("drv")] == [f"drv{X.NO_RISK}"]
