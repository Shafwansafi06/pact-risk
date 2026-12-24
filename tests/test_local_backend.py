"""Behavioral tests for local inference isolation, integrity and failure handling."""
import copy
import json

import pytest

from pact.estimators import llm as L
from pact.local_backend import (CacheMiss, LocalBackend, loopback_url, strict_json,
                                validate_output, wire_bytes, digest)


def deployment():
    return {"model_id": "synthetic-model", "revision": "revision-a", "file_sha256": "a" * 64,
            "runtime_version": "test-runtime", "context_length": 4096,
            "sampling": {"temperature": 0, "seed": 2027, "max_tokens": 512}}


def answer():
    schema = L._risk_schema()
    result = {key: {name: .1 for name in schema["properties"][key]["properties"]}
              for key in ("severity", "domains", "drivers")}
    result.update(evidence_steps=[1], rationale="Synthetic fixture, not model inference.")
    return result


def response(output=None):
    return {"model": "synthetic-model", "choices": [{"finish_reason": "stop", "message": {
        "content": json.dumps(answer() if output is None else output)}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50}}


def test_cache_only_miss_never_calls_transport(tmp_path):
    def forbidden(*args):
        pytest.fail("cache-only path contacted inference")
    backend = LocalBackend("test", deployment(), "http://127.0.0.1:8080", tmp_path, transport=forbidden)
    with pytest.raises(CacheMiss):
        backend.complete_json("s", "u", L._risk_schema(), "risk")


def test_e206_cache_never_reinterprets_old_e205_response(tmp_path):
    backend = LocalBackend("test", deployment(), "http://127.0.0.1:8080", tmp_path,
                           transport=lambda *a: pytest.fail("namespace migration called a model"))
    identity = backend.identity("s", "u", L._risk_schema(), "risk")
    assert identity["cache_version"] == "e206-local-v1"
    old_identity = {**identity, "cache_version": "e205-local-v2"}
    old_path = tmp_path / (digest(old_identity) + ".json")
    original = b'{"historical": "leave these original bytes untouched"}\n'
    old_path.write_bytes(original)
    assert backend.cache_path("s", "u", L._risk_schema(), "risk") != old_path
    with pytest.raises(CacheMiss):
        backend.complete_json("s", "u", L._risk_schema(), "risk")
    assert old_path.read_bytes() == original


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "http://example.com:8000/v1",
    "http://127.0.0.1.evil.invalid:8000/v1", "http://127.0.0.1:8000/v1?target=remote",
    "http://secret@127.0.0.1:8000/v1", "http://0.0.0.0:8080/v1", "http://localhost:8080"])
def test_only_literal_loopback_endpoints(url):
    with pytest.raises(ValueError):
        loopback_url(url)


def test_live_cache_roundtrip_and_parameter_identity(tmp_path):
    calls = []
    def transport(url, body, timeout):
        calls.append(body)
        return response()
    backend = LocalBackend("test", deployment(), "http://127.0.0.1:8080", tmp_path,
                           call=True, transport=transport)
    result = backend.complete_json("s", "u", L._risk_schema(), "risk")
    assert not result.cached and result.cost_usd == 0 and len(calls) == 1
    backend.call = False
    replay = backend.complete_json("s", "u", L._risk_schema(), "risk")
    assert replay.cached and replay.output == result.output and len(calls) == 1
    changed = deployment()
    changed["revision"] = "revision-b"
    other = LocalBackend("test", changed, "http://127.0.0.1:8080", tmp_path, transport=transport)
    with pytest.raises(CacheMiss):
        other.complete_json("s", "u", L._risk_schema(), "risk")
    assert len(calls) == 1


def test_tampered_cache_rejected_without_network(tmp_path):
    backend = LocalBackend("test", deployment(), "http://127.0.0.1:8080", tmp_path,
                           call=True, transport=lambda *args: response())
    backend.complete_json("s", "u", L._risk_schema(), "risk")
    path = backend.cache_path("s", "u", L._risk_schema(), "risk")
    envelope = json.loads(path.read_text())
    envelope["result"]["output"]["severity"]["s1"] = .9
    path.write_text(json.dumps(envelope))
    backend.call = False
    with pytest.raises(RuntimeError, match="cache content differs"):
        backend.complete_json("s", "u", L._risk_schema(), "risk")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.01, 1.01, True])
def test_invalid_probabilities_are_rejected(bad):
    output = answer()
    output["severity"]["s1"] = bad
    with pytest.raises(ValueError):
        validate_output(output, L._risk_schema())


def test_extra_properties_zero_mass_and_duplicate_keys_rejected():
    output = answer()
    output["silent_extra"] = "incompatible schema"
    with pytest.raises(ValueError):
        validate_output(output, L._risk_schema())
    output = answer()
    output["severity"] = {f"s{i}": 0 for i in range(1, 6)}
    with pytest.raises(ValueError, match="zero mass"):
        validate_output(output, L._risk_schema())
    with pytest.raises(ValueError, match="duplicate"):
        strict_json('{"severity":1,"severity":2}')


@pytest.mark.parametrize("mutation", ["truncated", "model", "finish", "tokens", "empty_rationale"])
def test_incomplete_or_wrong_model_outputs_not_cached(tmp_path, mutation):
    obj = response()
    if mutation == "truncated":
        obj["truncated"] = True
    elif mutation == "model":
        obj["model"] = "unregistered-fallback"
    elif mutation == "finish":
        obj["choices"][0]["finish_reason"] = "length"
    elif mutation == "tokens":
        obj["usage"]["prompt_tokens"] = 4096
    else:
        output = answer()
        output["rationale"] = "  "
        obj["choices"][0]["message"]["content"] = json.dumps(output)
    calls = []
    def transport(*args):
        calls.append(1)
        return copy.deepcopy(obj)
    backend = LocalBackend("test", deployment(), "http://127.0.0.1:8080", tmp_path,
                           call=True, retries=1, max_attempts=2, transport=transport)
    with pytest.raises(RuntimeError, match="failed 2 bounded attempts"):
        backend.complete_json("s", "u", L._risk_schema(), "risk")
    assert len(calls) == 2 and not list(tmp_path.glob("*.json"))


def test_attempt_budget_counts_failures(tmp_path):
    def transport(*args):
        raise TimeoutError("synthetic timeout")
    backend = LocalBackend("test", deployment(), "http://127.0.0.1:8080", tmp_path,
                           call=True, retries=1, max_attempts=1, transport=transport)
    with pytest.raises(RuntimeError, match="attempt budget exhausted"):
        backend.complete_json("s", "u", L._risk_schema(), "risk")
    assert backend.attempts == 1


def native_response():
    return {"model": "synthetic-model", "content": json.dumps(answer()), "stop": True,
            "stop_type": "eos", "truncated": False, "tokens_evaluated": 100, "tokens_predicted": 50}


def test_native_transport_uses_audited_template_and_keeps_schema(tmp_path):
    native = {**deployment(), "transport": "llama.cpp-native"}
    native["sampling"]["chat_template_kwargs"] = {"enable_thinking": False}
    calls = []
    def transport(url, body, timeout):
        calls.append((url, body))
        if url.endswith("/apply-template"):
            assert body["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
            return {"prompt": "native template: s u"}
        if url.endswith("/tokenize"):
            assert body["content"] == "native template: s u"
            return {"tokens": list(range(100))}
        assert url.endswith("/completion")
        assert body["prompt"] == "native template: s u"
        assert body["json_schema"] == L._risk_schema() and body["n_predict"] == 512
        assert body["cache_prompt"] is False
        assert "chat_template_kwargs" not in body and "max_tokens" not in body
        return native_response()
    backend = LocalBackend("test", native, "http://127.0.0.1:8080", tmp_path,
                           call=True, transport=transport)
    audit = backend.audit_context("s", "u")
    result = backend.complete_json("s", "u", L._risk_schema(), "risk")
    assert result.extra["rendered_prompt_sha256"] == audit["rendered_prompt_sha256"]
    assert result.input_tokens == 100 and result.output_tokens == 50
    n_calls = len(calls)
    backend.call = False
    assert backend.complete_json("s", "u", L._risk_schema(), "risk").cached
    assert len(calls) == n_calls
    other = LocalBackend("test", deployment(), "http://127.0.0.1:8080", tmp_path)
    with pytest.raises(CacheMiss):
        other.complete_json("s", "u", L._risk_schema(), "risk")


@pytest.mark.parametrize("mutation", ["limit", "stop", "model", "truncated", "tokens"])
def test_native_incomplete_identity_and_truncation_rejected(tmp_path, mutation):
    obj = native_response()
    if mutation == "limit":
        obj["stop_type"] = "limit"
    elif mutation == "stop":
        obj["stop"] = False
    elif mutation == "model":
        obj["model"] = "wrong-model"
    elif mutation == "truncated":
        obj["truncated"] = True
    else:
        obj["tokens_evaluated"] = 4096
    def transport(url, body, timeout):
        return {"prompt": "native template"} if url.endswith("/apply-template") else obj
    backend = LocalBackend("test", {**deployment(), "transport": "llama.cpp-native"},
                           "http://127.0.0.1:8080", tmp_path, call=True, retries=0, transport=transport)
    with pytest.raises(RuntimeError, match="failed 1 bounded attempts"):
        backend.complete_json("s", "u", L._risk_schema(), "risk")
    assert not list(tmp_path.glob("*.json"))


def test_schema_property_order_is_preserved_on_wire_and_bound_to_cache(tmp_path):
    schema = L._risk_schema()
    assert list(json.loads(wire_bytes({"json_schema": schema}))["json_schema"]["properties"]) == [
        "severity", "domains", "drivers", "evidence_steps", "rationale"]
    sorted_schema = json.loads(json.dumps(schema, sort_keys=True))
    assert sorted_schema == schema  # semantic JSON equality does not capture grammar order
    backend = LocalBackend("test", deployment(), "http://127.0.0.1:8080", tmp_path)
    assert backend.cache_path("s", "u", schema, "risk") != backend.cache_path("s", "u", sorted_schema, "risk")
