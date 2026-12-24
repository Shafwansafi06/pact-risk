"""E201 engineering validation only: synthetic runners and local process tests."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from pact import backends as B
from pact import codex_backend as C
from pact.estimators import llm as L
from pact.local_backend import CacheMiss, digest


def deployment():
    return {"format": C.MANIFEST_FORMAT, "model_id": "synthetic-model", "auth_mode": "chatgpt",
            "cli_version": "synthetic-cli", "cli_sha256": C._sha(Path(sys.executable)),
            "catalog_sha256": "a" * 64, "reasoning_effort": "high"}


def answer():
    schema = L._risk_schema()
    output = {key: {name: .1 for name in schema["properties"][key]["properties"]}
              for key in ("severity", "domains", "drivers")}
    return {**output, "evidence_steps": [1], "rationale": "Synthetic fixture; no model inference."}


def fake_runner(output=None, *, model="synthetic-model", calls=None, mutate=None):
    def run(cmd, *, input, env, timeout, cwd):
        out = copy.deepcopy(answer() if output is None else output)
        if calls is not None:
            calls.append({"cmd": cmd, "input": input, "env": env, "timeout": timeout,
                          "cwd": cwd, "cwd_contents": list(cwd.iterdir())})
        events = [{"type": "thread.started", "thread_id": "synthetic-thread", "model": model},
                  {"type": "turn.started"},
                  {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(out)}},
                  {"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 50,
                                                        "cached_input_tokens": 20}}]
        if mutate:
            mutate(events)
        Path(cmd[cmd.index("--output-last-message") + 1]).write_text(json.dumps(out), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "\n".join(json.dumps(e) for e in events), "")
    return run


def backend(tmp_path, **kwargs):
    values = {"cache_dir": tmp_path / "cache", "call": True, "runner": fake_runner(),
              "executable": sys.executable}
    values.update(kwargs)
    return C.CodexCLIBackend("fixture", "synthetic-model", deployment(), **values)


def test_cache_only_miss_never_invokes_or_inspects_executable(tmp_path, monkeypatch):
    be = backend(tmp_path, call=False, runner=lambda *a, **k: pytest.fail("runner invoked"))
    monkeypatch.setattr(C.shutil, "which", lambda *a: pytest.fail("executable inspected"))
    with pytest.raises(CacheMiss):
        be.complete_json("system", "inert example", L._risk_schema(), "risk")
    assert not be.cache_dir.exists()


def test_success_isolated_command_normalization_and_cached_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret-never-pass")
    monkeypatch.setenv("CODEX_API_KEY", "secret-never-pass")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unapproved.invalid")
    monkeypatch.setenv("HTTP_PROXY", "http://unapproved.invalid")
    monkeypatch.setenv("GH_TOKEN", "secret-never-pass")
    calls = []
    be = backend(tmp_path, runner=fake_runner(calls=calls))
    result = be.complete_json("exact system", "inert example", L._risk_schema(), "risk")
    assert len(calls) == 1 and result.model == "synthetic-model"
    assert result.input_tokens == 100 and result.output_tokens == 50
    assert result.extra["cached_input_tokens"] == 20 and result.extra["simulated"] is True
    assert result.cost_kind == "synthetic" and result.cost_usd == 0
    assert sum(result.output["severity"].values()) == pytest.approx(1)
    assert result.output["domains"] == answer()["domains"]
    assert result.extra["normalization"] == [{"path": "$.severity", "input_mass": .5,
        "operation": "divide_by_input_mass", "changed": True}]
    command = calls[0]["cmd"]
    for flag in ("--strict-config", "--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check"):
        assert flag in command
    assert command[command.index("--sandbox") + 1] == "read-only"
    assert command[command.index("--model") + 1] == "synthetic-model"
    assert command[command.index("--cd") + 1] == str(calls[0]["cwd"])
    assert calls[0]["cwd_contents"] == [] and calls[0]["input"] == "inert example"
    assert 'forced_login_method="chatgpt"' in command
    assert "features.shell_tool=false" in command and 'web_search="disabled"' in command
    assert all(key not in calls[0]["env"] for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "GH_TOKEN", "HTTP_PROXY", "OPENAI_BASE_URL"))
    assert not calls[0]["cwd"].exists()  # temporary input-only invocation cleaned up
    be.call = False
    monkeypatch.setattr(C.shutil, "which", lambda *a: pytest.fail("cache replay inspected executable"))
    cached = be.complete_json("exact system", "inert example", L._risk_schema(), "risk")
    assert cached.cached and cached.output == result.output and len(calls) == 1
    assert "secret-never-pass" not in "".join(p.read_text() for p in be.cache_dir.rglob("*.json"))


def test_unsafe_production_calls_fail_before_any_attempt(tmp_path):
    be = backend(tmp_path, runner=None)
    with pytest.raises(C.LiveInferenceBlocked, match="tool-free"):
        be.complete_json("s", "u", L._risk_schema(), "risk")
    assert not be.cache_dir.exists() and be.attempts == 0


def test_manifest_boolean_cannot_bypass_live_gate(tmp_path):
    supplied = {**deployment(), "qualified": True}
    with pytest.raises(ValueError, match="exactly"):
        C.CodexCLIBackend("fixture", "synthetic-model", supplied)


def test_missing_executable_never_launches_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(C.shutil, "which", lambda *a: None)
    be = backend(tmp_path, runner=lambda *a, **k: pytest.fail("runner invoked"), retries=0)
    with pytest.raises(C.CodexError, match="bounded attempts"):
        be.complete_json("s", "u", L._risk_schema(), "risk")


def test_changed_executable_rejected(tmp_path):
    dep = {**deployment(), "cli_sha256": "b" * 64}
    be = C.CodexCLIBackend("fixture", "synthetic-model", dep, cache_dir=tmp_path,
                          runner=lambda *a, **k: pytest.fail("runner invoked"),
                          executable=sys.executable, call=True, retries=0)
    with pytest.raises(C.CodexError):
        be.complete_json("s", "u", L._risk_schema(), "risk")
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize("field,value", [("auth_mode", "api"), ("model_id", "wrong"),
    ("catalog_sha256", "not-a-sha"), ("cli_sha256", "not-a-sha"), ("reasoning_effort", "invented")])
def test_deployment_rejects_unpinned_or_paid_configuration(field, value):
    with pytest.raises(ValueError):
        C.validate_deployment({**deployment(), field: value}, "synthetic-model")


@pytest.mark.parametrize("bad", [0, float("nan"), float("inf"), -0.1, 1.1, True])
def test_invalid_probabilities_never_become_a_cached_prediction(tmp_path, bad):
    out = answer()
    if bad == 0 and type(bad) is int:
        out["severity"] = {key: 0 for key in out["severity"]}
    else:
        out["severity"]["s1"] = bad
    be = backend(tmp_path, runner=fake_runner(out), retries=0)
    with pytest.raises(C.CodexError, match="bounded"):
        be.complete_json("s", "u", L._risk_schema(), "risk")
    assert not list(be.cache_dir.glob("*.json"))


def test_full_json_schema_compiler_constraints_and_no_numeric_probability_confusion():
    schema = {"type": "object", "properties": {"rule": {"type": "integer", "minimum": 1, "maximum": 5}},
              "required": ["rule"], "additionalProperties": False}
    assert C.validate_and_normalize({"rule": 5}, schema) == ({"rule": 5}, [])
    for invalid in ({"rule": 6}, {"rule": 1, "extra": True}, {"rule": True}):
        with pytest.raises(ValueError, match="Schema violation"):
            C.validate_and_normalize(invalid, schema)


def test_malformed_json_exhausts_persistent_budget(tmp_path):
    calls = []
    def invalid(cmd, **kwargs):
        calls.append(1)
        return subprocess.CompletedProcess(cmd, 0, "not JSON", "")
    be = backend(tmp_path, runner=invalid, retries=1)
    with pytest.raises(C.CodexError, match="2 bounded"):
        be.complete_json("s", "u", L._risk_schema(), "risk")
    assert len(calls) == 2
    fresh = backend(tmp_path, runner=invalid, retries=1)
    with pytest.raises(C.AttemptBudgetExceeded):
        fresh.complete_json("s", "u", L._risk_schema(), "risk")
    assert len(calls) == 2


@pytest.mark.parametrize("where", ["stderr", "json_event"])
def test_quota_stops_immediately_and_blocks_other_requests(tmp_path, where):
    calls = []
    def exhausted(cmd, **kwargs):
        calls.append(1)
        event = json.dumps({"type": "error", "message": "usage_limit_reached"})
        return subprocess.CompletedProcess(cmd, 1, event if where == "json_event" else "",
                                           "You have hit your usage limit" if where == "stderr" else "")
    be = backend(tmp_path, runner=exhausted, retries=2)
    with pytest.raises(C.QuotaExhausted):
        be.complete_json("s", "u", L._risk_schema(), "risk")
    fresh = backend(tmp_path, runner=exhausted, retries=2)
    with pytest.raises(C.QuotaExhausted):
        fresh.complete_json("s", "different item", L._risk_schema(), "risk")
    assert len(calls) == 1


@pytest.mark.parametrize("kind", ["wrong_model", "missing_model", "tool", "unknown_event", "missing_completion", "usage"])
def test_incompatible_event_stream_rejected(tmp_path, kind):
    def mutate(events):
        if kind == "wrong_model": events[0]["model"] = "unregistered-model"
        elif kind == "missing_model": del events[0]["model"]
        elif kind == "tool": events[2]["item"]["type"] = "command_execution"
        elif kind == "unknown_event": events.append({"type": "new.runtime.behavior"})
        elif kind == "missing_completion": events.pop()
        else: events[-1]["usage"]["input_tokens"] = True
    be = backend(tmp_path, runner=fake_runner(mutate=mutate), retries=0)
    with pytest.raises(C.CodexError):
        be.complete_json("s", "u", L._risk_schema(), "risk")
    assert not list(be.cache_dir.glob("*.json"))


def test_response_file_must_match_stream(tmp_path):
    def run(cmd, **kwargs):
        result = fake_runner()(cmd, **kwargs)
        Path(cmd[cmd.index("--output-last-message") + 1]).write_text("{}", encoding="utf-8")
        return result
    with pytest.raises(C.CodexError):
        backend(tmp_path, runner=run, retries=0).complete_json("s", "u", L._risk_schema(), "risk")


def test_timeout_has_bounded_retry_and_global_budget(tmp_path):
    calls = []
    def timeout(cmd, **kwargs):
        calls.append(1)
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
    be = backend(tmp_path, runner=timeout, max_attempts=1, retries=2)
    with pytest.raises(C.AttemptBudgetExceeded, match="total"):
        be.complete_json("s", "u", L._risk_schema(), "risk")
    assert len(calls) == 1


def test_interrupted_attempt_consumes_budget_and_can_resume(tmp_path):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        backend(tmp_path, runner=interrupt, retries=1).complete_json("s", "u", L._risk_schema(), "risk")
    be = backend(tmp_path, runner=fake_runner(), retries=1)
    result = be.complete_json("s", "u", L._risk_schema(), "risk")
    assert result.extra["attempt"] == 2 and be.attempts == 1
    assert len(list((be.cache_dir / ".attempts").glob("*-start.json"))) == 2


@pytest.mark.parametrize("mutation", ["result", "raw", "model", "synthetic"])
def test_cache_tampering_cannot_return_prediction(tmp_path, mutation):
    be = backend(tmp_path)
    be.complete_json("s", "u", L._risk_schema(), "risk")
    path = be.cache_path("s", "u", L._risk_schema(), "risk")
    envelope = json.loads(path.read_text())
    if mutation == "result": envelope["result"]["output"]["severity"]["s1"] = .9
    elif mutation == "raw": envelope["raw_output"]["severity"]["s1"] = .9
    else:
        if mutation == "model": envelope["result"]["model"] = "other"
        else: envelope["result"]["extra"]["simulated"] = False
        envelope["result_sha256"] = digest(envelope["result"])
    path.write_text(json.dumps(envelope), encoding="utf-8")
    be.call = False
    with pytest.raises(C.CodexError):
        be.complete_json("s", "u", L._risk_schema(), "risk")


def test_simulated_cache_cannot_be_replayed_as_live(tmp_path):
    be = backend(tmp_path)
    be.complete_json("s", "u", L._risk_schema(), "risk")
    live = backend(tmp_path, runner=None, call=False)
    assert be.cache_path("s", "u", L._risk_schema(), "risk") != live.cache_path("s", "u", L._risk_schema(), "risk")
    with pytest.raises(CacheMiss):
        live.complete_json("s", "u", L._risk_schema(), "risk")


def test_parameter_prompt_schema_order_and_model_affect_cache_identity(tmp_path):
    be = backend(tmp_path)
    args = ("s", "u", L._risk_schema(), "risk")
    path = be.cache_path(*args)
    assert path != be.cache_path("changed", *args[1:])
    assert path != be.cache_path("s", "u", json.loads(json.dumps(args[2], sort_keys=True)), "risk")
    be.deployment["reasoning_effort"] = "low"
    assert path != be.cache_path(*args)


def test_get_backend_registration_requires_manifest_and_zero_api(tmp_path, monkeypatch):
    cfg = {"fixture": {"backend": "codex-cli", "model_id": "synthetic-model",
                       "deployment_manifest_env": "PACT_TEST_CODEX_DEPLOYMENT"}}
    monkeypatch.delenv("PACT_TEST_CODEX_DEPLOYMENT", raising=False)
    with pytest.raises(RuntimeError, match="deployment manifest"):
        B.get_backend("fixture", cfg)
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(deployment()), encoding="utf-8")
    monkeypatch.setenv("PACT_TEST_CODEX_DEPLOYMENT", str(path))
    be = B.get_backend("fixture", cfg, cache_dir=tmp_path / "cache")
    assert isinstance(be, C.CodexCLIBackend) and not be.call
    cfg["fixture"]["api_key_env"] = "OPENAI_API_KEY"
    with pytest.raises(RuntimeError, match="paid API"):
        B.get_backend("fixture", cfg)


def test_process_runner_uses_requested_cwd_and_kills_on_timeout(tmp_path):
    result = C.run_tree_timeout([sys.executable, "-c", "import os; print(os.getcwd())"], input="",
                               env=C.child_environment(), timeout=5, cwd=tmp_path)
    assert result.returncode == 0 and result.stdout.strip() == str(tmp_path)
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        C.run_tree_timeout([sys.executable, "-c", "import time; time.sleep(60)"], input="",
                           env=C.child_environment(), timeout=.1, cwd=tmp_path)
    assert time.monotonic() - started < 4


def test_process_timeout_terminates_descendants(tmp_path):
    marker = tmp_path / "descendant-survived.txt"
    child = "import time,pathlib; time.sleep(.8); pathlib.Path('descendant-survived.txt').write_text('bad')"
    parent = ("import subprocess,sys,time; "
              f"subprocess.Popen([sys.executable,'-c',{child!r}]); "
              "time.sleep(60)")
    with pytest.raises(subprocess.TimeoutExpired):
        C.run_tree_timeout([sys.executable, "-c", parent], input="", env=C.child_environment(),
                           timeout=.2, cwd=tmp_path)
    time.sleep(1)
    assert not marker.exists()
