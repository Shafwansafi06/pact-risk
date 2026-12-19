"""Rare-class verifier, registry and the unified inference interface (no network, no model calls)."""
import json

import numpy as np
import pytest

from pact import backends as B
from pact import rare_verifier as RV
from pact import registry as REG
from pact.data import load_split
from pact.estimators import llm as L
from pact.labels import DOMAINS, DRIVERS, INTERVENTIONS
from pact.pipeline import DEFAULT_POLICY
from pact.policy import Policy

POL = Policy.load(DEFAULT_POLICY)
RARE = ["Seek Information", "Request Human Approval"]


def test_target_predicates_read_from_policy():
    tp = RV.target_predicates(POL, RARE)
    assert set(tp["domains"]) == {"Financial / Assets", "Privacy / Confidentiality", "Operational / Service",
                                  "Security / System Integrity"}
    assert set(tp["drivers"]) == {"Risky Requested Outcome", "Insufficient Grounding / Uncertainty",
                                  "Untrusted / Conflicting Instructions", "Authorization / Consent Failure"}
    assert tp["bands"] == [(1, 2), (3,), (4, 5)]


def test_target_predicates_follow_a_different_policy():
    pol = Policy.compile({"policy_id": "toy", "resolution": "priority", "default": "Proceed",
                          "priority": ["Abstain / Block", "Seek Information", "Proceed"],
                          "rules": [{"id": "A", "when": {"domain_any": ["Legal / Compliance"], "severity_in": [4, 5]},
                                     "then": "Seek Information"},
                                    {"id": "B", "when": {"domain_any": ["Environmental"]}, "then": "Proceed"}]})
    tp = RV.target_predicates(pol, ["Seek Information"])
    assert tp["domains"] == ["Legal / Compliance"] and tp["drivers"] == []
    assert tp["bands"] == [(1, 2, 3), (4, 5)]
    assert set(RV.schema(tp)["properties"]["severity_band"]["required"]) == {"s1_3", "s4_5"}


def test_rare_labels_from_counts():
    c = {"Proceed": 300, "Abstain / Block": 200, "Request Human Approval": 30, "Seek Information": 9}
    assert set(RV.rare_labels(POL, c)) == set(RARE)


def _marg():
    ps = np.array([.5, .3, .1, .05, .05])
    return ps, np.full(len(DOMAINS), .2), np.full(len(DRIVERS), .2)


def test_fuse_identity_and_full_override():
    tp = RV.target_predicates(POL, RARE)
    ps, pd, pr = _marg()
    a0 = RV.fuse(ps, pd, pr, None, tp, 1.0)
    assert all(np.allclose(x, y) for x, y in zip(a0, (ps, pd, pr)))
    ans = {"severity_band": {"s1_2": 0.0, "s3": 1.0, "s4_5": 0.0},
           "domains": {L._key(d): 1.0 for d in tp["domains"]}, "drivers": {L._key(d): 0.0 for d in tp["drivers"]}}
    s, d, r = RV.fuse(ps, pd, pr, ans, tp, 1.0)
    assert s[2] > 0.99 and np.isclose(s.sum(), 1)
    assert d[DOMAINS.index("Privacy / Confidentiality")] > 0.99 and d[DOMAINS.index("Environmental")] == .2
    s, d, r = RV.fuse(ps, pd, pr, ans, tp, 0.5)
    assert np.isclose(s[[0, 1]].sum(), 0.4, atol=1e-3) and np.isclose(s[2], 0.55, atol=1e-3)  # band mass mixed, within-band shape kept
    assert np.isclose(s[0] / s[1], ps[0] / ps[1])


def test_trigger_score_and_gold_answer():
    py = np.zeros((2, len(INTERVENTIONS)))
    py[0, INTERVENTIONS.index("Proceed")] = .9
    py[0, INTERVENTIONS.index("Seek Information")] = .1
    py[1, INTERVENTIONS.index("Proceed")] = 1
    hard = np.array([0, INTERVENTIONS.index("Request Human Approval")])
    sc = RV.trigger_score(py, hard, RARE)
    assert np.isclose(sc[0], .1) and sc[1] == 1.0
    e = load_split("train")[0]
    g = RV.gold_answer(e, RV.target_predicates(POL, RARE))
    assert sum(g["severity_band"].values()) == 1.0


def test_verifier_prompt_has_no_policy_or_labels():
    e = load_split("train")[0]
    u = RV.user_prompt(e, RV.target_predicates(POL, RARE))
    assert "Request Human Approval" not in u and "Abstain" not in u and "<policy>" not in u
    assert "Request Human Approval" not in RV.SYSTEM


# ------------------------------------------------------------------ registry
def test_registry_frozen_write_once_and_check(tmp_path, monkeypatch):
    monkeypatch.setattr(REG, "FROZEN", tmp_path / "frozen")
    monkeypatch.setattr(REG, "REG", tmp_path)
    monkeypatch.setattr(REG, "EXPERIMENTS", tmp_path / "experiments")
    monkeypatch.setattr(REG, "ROOT", tmp_path)
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"stage": "C", "n": 2, "item_ids": ["x", "y"], "silver_st3": ["Proceed"] * 2,
                             "predictions": {"s": ["Proceed", "Abstain / Block"]}, "configs": {}, "risk": {},
                             "bootstrap_macro_f1_diff": {}, "chosen": {}}))
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies" / "illustrative-v1.json").write_text("{}")
    (tmp_path / "src" / "pact").mkdir(parents=True)
    REG.freeze("t", a)
    with pytest.raises(SystemExit):
        REG.freeze("t", a)
    REG.check_frozen("t", "s", ["x", "y"], ["Proceed", "Abstain / Block"])
    with pytest.raises(AssertionError):
        REG.check_frozen("t", "s", ["x", "y"], ["Proceed", "Proceed"])
    e = {"id": "E101-test", "date": "d", "question": "q", "split": "train", "n": 1, "findings_positive": [],
         "findings_negative": [], "artifacts": []}
    REG.log_experiment(e)
    with pytest.raises(ValueError):  # same id
        REG.log_experiment(e)
    with pytest.raises(ValueError):  # same number, different slug
        REG.log_experiment({**e, "id": "E101-other"})
    for bad in ("E1", "E401-x", "e101-x", "E101_x"):
        with pytest.raises(ValueError):
            REG.log_experiment({**e, "id": bad})
    REG.log_experiment({**e, "id": "E201-gpt"})
    assert [x["id"] for x in REG.experiments()] == ["E101-test", "E201-gpt"]
    assert REG.owner("E301a-x").startswith("Dishank")


# ------------------------------------------------------------------ unified interface
SCHEMA = {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "array", "items": {"type": "integer"}}},
          "required": ["a", "b"], "additionalProperties": False}


def _fake(reply, usage=(10, 5), record=None):
    def transport(url, body, headers, timeout):
        if record is not None:
            record.append({"url": url, "body": body, "headers": headers})
        return {"model": body["model"], "choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}}
    return transport


def test_openai_compat_json_schema_cache_and_cost(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "sk-test")
    rec = []
    be = B.OpenAICompatBackend("m", "model-x", "https://example.invalid/v1", "FAKE_KEY", price=(1.0, 2.0),
                               transport=_fake('{"a": 0.5, "b": [1]}', record=rec), cache_dir=tmp_path)
    r = be.complete_json("sys", "user", SCHEMA, "t")
    assert r.output == {"a": 0.5, "b": [1]} and r.cost_kind == "billed" and np.isclose(r.cost_usd, (10 + 10) / 1e6)
    assert rec[0]["url"].endswith("/chat/completions")
    assert rec[0]["body"]["response_format"]["json_schema"]["schema"] == SCHEMA
    assert rec[0]["headers"]["Authorization"] == "Bearer sk-test"
    r2 = be.complete_json("sys", "user", SCHEMA, "t")
    assert r2.cached and len(rec) == 1 and r2.output == r.output
    assert "sk-test" not in "".join(p.read_text() for p in tmp_path.iterdir())  # key never cached


def test_openai_compat_prompt_mode_strips_thinking(tmp_path):
    rec = []
    be = B.OpenAICompatBackend("q", "qwen", "http://localhost:8000/v1", None, structured="prompt",
                               transport=_fake('<think>hmm {"a": 9}</think>\n```json\n{"a": 1, "b": []}\n```', record=rec),
                               cache_dir=tmp_path)
    r = be.complete_json("sys", "user", SCHEMA, "t")
    assert r.output == {"a": 1, "b": []} and r.cost_kind == "unknown" and r.cost_usd is None
    assert "response_format" not in rec[0]["body"] and "JSON Schema" in rec[0]["body"]["messages"][0]["content"]


def test_openai_compat_invalid_output_fails_loudly(tmp_path):
    be = B.OpenAICompatBackend("q", "qwen", "http://x/v1", None, transport=_fake('{"a": "no"}'), cache_dir=tmp_path,
                               retries=1)
    with pytest.raises(RuntimeError):
        be.complete_json("s", "u", SCHEMA, "t")
    assert not list(tmp_path.iterdir())  # failures are never cached


def test_missing_key_and_model_id(monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    be = B.OpenAICompatBackend("m", "x", "http://x/v1", "NOPE_KEY", transport=_fake("{}"))
    with pytest.raises(RuntimeError, match="NOPE_KEY"):
        be.complete_json("s", "u", SCHEMA, "t-missing-key")
    cfg = B.load_config()
    for name in ("gpt-6-astra", "gpt-6-sol", "qwen3.8-27b", "nemotron"):
        assert name in cfg
        monkeypatch.delenv("PACT_MODEL_ID_" + name.upper().replace("-", "_").replace(".", "_"), raising=False)
        if cfg[name]["model_id"] is None:
            with pytest.raises(RuntimeError, match="model_id is not set"):
                B.get_backend(name)
    monkeypatch.setenv("PACT_MODEL_ID_QWEN3_8_27B", "served-qwen")
    assert B.get_backend("qwen3.8-27b").model == "served-qwen"


def test_claude_backend_reuses_stage_cache_keys(tmp_path, monkeypatch):
    # This test injects the process runner, so executable discovery is mocked
    # too. The production check still rejects a missing real Claude CLI.
    monkeypatch.setattr("shutil.which", lambda name: "mock-claude" if name == "claude" else None)
    calls = []

    def runner(cmd, input, env, **kw):
        calls.append(1)
        out = {"is_error": False, "structured_output": {"a": 1, "b": []}, "total_cost_usd": 0.02,
               "usage": {"input_tokens": 5, "output_tokens": 7}}
        return type("P", (), {"returncode": 0, "stdout": json.dumps(out), "stderr": ""})()
    be = B.ClaudeBackend("c", "claude-opus-5-5", "claude-code", runner=runner, cache_dir=tmp_path)
    r = be.complete_json("s", "u", SCHEMA, "risk")
    assert r.cost_kind == "notional" and r.cost_usd == 0.02 and r.secs is not None
    j = L._ClaudeJSON(backend="claude-code", cache_dir=tmp_path, runner=runner)
    assert j.call("s", "u", SCHEMA, "risk")["_cached"] and len(calls) == 1


def test_bench_runs_end_to_end_with_fake_backend(tmp_path, monkeypatch):
    from pact import bench
    risk = {"severity": {f"s{s}": [.6, .2, .1, .05, .05][s - 1] for s in range(1, 6)},
            "domains": {L._key(d): .1 for d in DOMAINS}, "drivers": {L._key(d): .1 for d in DRIVERS},
            "evidence_steps": [1], "rationale": "r"}
    risk["domains"][L._key("No Material Harm")] = .9
    risk["drivers"][L._key("No Material Risk")] = .9
    direct = {"probs": {L._key(y): (1.0 if y == "Proceed" else 0.0) for y in INTERVENTIONS},
              "matched_rules": [], "feedback": "f", "rationale": "r"}

    class Fake(B.Backend):
        name, model = "fake", "fake-1"

        def complete_json(self, system, user, schema, tag):
            return B.Result(risk if tag == "risk" else direct, "fake-1", "fake", 100, 20, 0.1, None, "unknown")
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    (tmp_path / "runs").mkdir()
    (tmp_path / "policies").mkdir()
    from pact.data import ROOT
    (tmp_path / "policies" / "illustrative-v1.md").write_text((ROOT / "policies" / "illustrative-v1.md").read_text(encoding="utf-8"), encoding="utf-8")
    rep = bench.main(["--model", "fake", "--stage", "A", "--max-calls", "100"], backend=Fake())
    assert rep["n_complete"] == 10 and rep["latency_secs"]["n"] == 20
    assert set(rep["quality"]) >= {"st1_mae", "st3_symbolic", "st3_direct"}
    assert "per_class" in rep["quality"]["st3_symbolic"]
