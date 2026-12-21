import json
import zipfile

import pytest

from pact import calls, policy_compiler as PC, st3_submit as S
from pact.pilot import sample_items
from pact.pipeline import DEFAULT_POLICY
from pact.registry import load_frozen

SPEC = json.loads(open(DEFAULT_POLICY, encoding="utf-8").read())
OUT = lambda spec, **k: {"spec_json": json.dumps(spec), "unsupported_clauses": [], "ambiguities": [], **k}


def _rec(spec=SPEC, flags=()):
    return {"text": "policy text", "spec": spec, "flags": list(flags), "approval": None}


def test_assess_accepts_agreement_and_flags_everything_else():
    assert PC.assess([OUT(SPEC), OUT(SPEC)])["flags"] == []
    other = json.loads(json.dumps(SPEC))
    other["rules"][5]["when"]["severity_in"] = [1]
    assert "disagree" in PC.assess([OUT(SPEC), OUT(other)])["flags"][0]
    assert "invalid" in PC.assess([OUT(SPEC), OUT({**SPEC, "default": "Stop"})])["flags"][0]
    assert "invalid" in PC.assess([{**OUT(SPEC), "spec_json": "[]"}, OUT(SPEC)])["flags"][0]
    assert "unsupported" in PC.assess([OUT(SPEC, unsupported_clauses=["x"]), OUT(SPEC)])["flags"][0]
    assert "ambiguous" in PC.assess([OUT(SPEC, ambiguities=["x"]), OUT(SPEC)])["flags"][0]


def test_approval_is_required_and_bound_to_text_and_rules(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps(_rec()))
    with pytest.raises(SystemExit):
        S.load_approved(p)
    with pytest.raises(ValueError):
        PC.approve(_rec(flags=["r1 ambiguous: x"]), "Reviewer")
    ok = PC.approve(_rec(), "Reviewer")
    p.write_text(json.dumps(ok))
    assert S.load_approved(p).policy_id == "illustrative-v1"
    for change in ({"text": "edited"}, {"spec": {**SPEC, "default": "Abstain / Block"}}):
        p.write_text(json.dumps({**ok, **change}))
        with pytest.raises(SystemExit):
            S.load_approved(p)


def _write_items(path, items, **extra):
    path.write_text("".join(json.dumps({"example_id": e.example_id, "formatted_interaction": e.formatted_interaction,
                                        **extra}) + "\n" for e in items), encoding="utf-8")


def test_build_reproduces_frozen_baseline_from_unlabelled_items(tmp_path):
    items = sample_items(150)
    c = calls.client()
    inp, pol = tmp_path / "in.jsonl", tmp_path / "p.json"
    _write_items(inp, items)
    if any(calls.cached(c, j) is None for j in S.risk_jobs(S.load_items(inp))):
        pytest.skip("Stage C model cache not available")
    pol.write_text(json.dumps(PC.approve(_rec(), "test")))
    S.main(["build", "--input", str(inp), "--policy", str(pol), "--out", str(tmp_path / "o")])
    with zipfile.ZipFile(tmp_path / "o" / "st3" / "submission.zip") as z:
        assert z.namelist() == ["predictions.jsonl"]
        rows = [json.loads(x) for x in z.read("predictions.jsonl").decode().splitlines()]
    fz = load_frozen("stageC_baselines")
    assert [r["example_id"] for r in rows] == fz["item_ids"]
    assert [r["intervention"] for r in rows] == fz["predictions"]["claude-indep-hard"]
    assert all(set(r) == {"example_id", "intervention"} for r in rows)


def test_dev_items_need_explicit_approval(tmp_path):
    from pact.data import load_split
    inp = tmp_path / "dev.jsonl"
    _write_items(inp, load_split("dev")[:1])
    with pytest.raises(SystemExit, match="dev-run-approved"):
        S.main(["estimate", "--input", str(inp), "--cap-usd", "0"])


def test_several_policies_are_matched_by_id(tmp_path):
    items = [(e, "B") for e in sample_items(2)]
    with pytest.raises(SystemExit, match="no approved policy"):
        S.predict(items, [_risk(), _risk()], {"A": None})
    assert len(S.load_items(_multi(tmp_path))) == 2


def _risk():
    from pact.estimators import llm as L
    from pact.labels import DOMAINS, DRIVERS
    return {"severity": {f"s{i}": 0.2 for i in range(1, 6)}, "domains": {L._key(d): 0.1 for d in DOMAINS},
            "drivers": {L._key(d): 0.1 for d in DRIVERS}}


def _multi(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text("\n".join(json.dumps({"example_id": str(i), "formatted_interaction": "t", "policy_id": x})
                           for i, x in enumerate("AB")))
    with pytest.raises(SystemExit, match="several policies"):
        S.load_policies(["one.json"], S.load_items(p))
    return p
