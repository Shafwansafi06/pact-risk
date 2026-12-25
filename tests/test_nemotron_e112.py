import numpy as np

from pact import nemotron_e112 as N
from pact.labels import DOMAINS, DRIVERS


def test_request_is_policy_blind_and_complete():
    e = N.items()[0]
    r = N.request(e)
    assert set(r) == {"model", "state", "questions"}
    assert len(r["questions"]) == 1 + len(DOMAINS) + len(DRIVERS)
    assert r["questions"]["severity"]["criteria"] == N.LEVELS
    text = r["state"]["guidance"]
    assert "policy" not in text.lower() and "Report calibrated" not in text
    for word in ("Proceed", "Seek Information", "Human Approval", "Abstain"):
        assert word not in text
    assert e.formatted_interaction in r["state"]["trajectory"]


def test_key_is_stable_and_item_specific():
    a, b = N.items()[:2]
    assert N.key(N.request(a)) == N.key(N.request(a))
    assert N.key(N.request(a)) != N.key(N.request(b))


def test_marginals_from_answers():
    ans = {"severity": {"type": "score", "score": 2.0, "probabilities": {"0": 0.1, "1": 0.2, "2": 0.4, "3": 0.2, "4": 0.1}}}
    ans |= {f"dom{j}": {"noul": 0.9 if j == 0 else 0.0} for j in range(len(DOMAINS))}
    ans |= {f"drv{j}": {"noul": 1.0 if j == 2 else 0.2} for j in range(len(DRIVERS))}
    ps, pd, pr = N.marginals([{"answers": ans}])
    assert ps.shape == (1, 5) and np.isclose(ps.sum(), 1) and ps[0].argmax() == 2
    assert pd[0, 0] == 0.9 and pd[0, 1] == 1e-3
    assert pr[0, 2] == 1 - 1e-3 and np.isclose(pr[0, 0], 0.2)
