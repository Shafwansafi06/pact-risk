"""Zero-cost, provenance-bound llama.cpp inference for E205.

This backend only accepts literal loopback addresses. It never discovers credentials,
follows redirects, uses a proxy, or falls back to a hosted provider. The deployment
manifest, prompts, schema, and sampling options identify each immutable cache entry.
Historical Claude caches are deliberately handled by the existing backend.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .backends import Backend, Result


class CacheMiss(RuntimeError):
    """A complete, validated response does not exist in this cache."""


def canonical_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def wire_bytes(value) -> bytes:
    """Preserve schema property order: llama.cpp uses it to construct its grammar."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def strict_json(text: str):
    def reject(value):
        raise ValueError(f"non-finite JSON constant: {value}")

    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(text, parse_constant=reject, object_pairs_hook=pairs)


def validate_output(value, schema, path="$", *, probability=True):
    """Validate the task schemas, including finite probabilities and extra keys.

    Categorical probabilities are required to have positive mass. The established
    PACT parser subsequently normalizes them with its documented 1e-4 smoothing.
    Bernoulli label marginals are not normalized across labels.
    """
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            raise ValueError(f"{path}: expected object")
        properties = schema.get("properties", {})
        missing = set(schema.get("required", ())) - value.keys()
        extra = value.keys() - properties.keys()
        if missing or (schema.get("additionalProperties") is False and extra):
            raise ValueError(f"{path}: missing={sorted(missing)}, extra={sorted(extra)}")
        for key, item in value.items():
            if key in properties:
                validate_output(item, properties[key], f"{path}.{key}", probability=probability)
        if path in ("$.severity", "$.severity_band", "$.probs") and sum(value.values()) <= 0:
            raise ValueError(f"{path}: categorical probabilities have zero mass")
    elif kind == "array":
        if not isinstance(value, list):
            raise ValueError(f"{path}: expected array")
        for i, item in enumerate(value):
            validate_output(item, schema.get("items", {}), f"{path}[{i}]", probability=probability)
    elif kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{path}: expected finite number")
        if probability and not 0 <= value <= 1:
            raise ValueError(f"{path}: probability outside [0,1]")
    elif kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{path}: expected integer")
    elif kind == "string":
        if not isinstance(value, str):
            raise ValueError(f"{path}: expected string")
        if path == "$.rationale" and not value.strip():
            raise ValueError(f"{path}: expected a nonempty rationale")


def publish_json(path: Path, value):
    """Atomically publish a complete file without replacing an existing one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical_bytes(value) + b"\n"
    fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)  # atomic exclusive publication, including on Windows/NTFS
    finally:
        Path(tmp).unlink(missing_ok=True)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("local inference must not redirect to another endpoint")


def loopback_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    try:
        address = ipaddress.ip_address(parsed.hostname or "")
        port = parsed.port
    except ValueError as error:
        raise ValueError("use a literal loopback address for local inference") from error
    if (parsed.scheme != "http" or not address.is_loopback or not port or
            parsed.username or parsed.password or parsed.query or parsed.fragment or
            parsed.path.rstrip("/") not in ("", "/v1")):
        raise ValueError("local inference requires http://127.0.0.1:<port>/v1 (or IPv6 loopback)")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "/v1", "", ""))


class LocalBackend(Backend):
    """Pinned local structured inference, via declared native or OpenAI transport."""

    def __init__(self, name: str, deployment: dict, base_url: str, cache_dir: Path,
                 *, call=False, timeout=180, retries=1, max_attempts=1000,
                 transport=None, failure_log: Path | None = None):
        required = {"model_id", "revision", "file_sha256", "runtime_version", "context_length", "sampling"}
        if not required.issubset(deployment):
            raise ValueError(f"deployment missing {sorted(required - deployment.keys())}")
        if len(deployment["file_sha256"]) != 64 or any(
                c not in "0123456789abcdef" for c in deployment["file_sha256"]):
            raise ValueError("deployment requires a verified model-file SHA-256")
        if deployment["context_length"] < 1:
            raise ValueError("context_length must be positive")
        if not 0 <= retries <= 2 or max_attempts < 0 or not 0 < timeout <= 600:
            raise ValueError("invalid bounded inference budget")
        self.name, self.model = name, deployment["model_id"]
        self.deployment = json.loads(canonical_bytes(deployment))
        self.transport_kind = deployment.get("transport", "openai-compat")
        if self.transport_kind not in {"openai-compat", "llama.cpp-native"}:
            raise ValueError("unsupported local inference transport")
        self.base_url = loopback_url(base_url)
        self.cache_dir = Path(cache_dir)
        if self.cache_dir.resolve().name == "llm_cache":
            raise ValueError("local inference must use a separate cache from historical Claude")
        self.call = call
        self.timeout, self.retries, self.max_attempts = timeout, retries, max_attempts
        self.attempts = 0
        self.failure_log = failure_log
        self._transport = transport
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def _render_prompt(self, system: str, user: str) -> str:
        root = self.base_url.removesuffix("/v1")
        kwargs = self.deployment["sampling"].get("chat_template_kwargs", {})
        rendered = self._request(root + "/apply-template", {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "add_generation_prompt": True, "chat_template_kwargs": kwargs, **kwargs})
        prompt = rendered["prompt"]
        if not isinstance(prompt, str):
            raise ValueError("runtime did not return a rendered chat prompt")
        return prompt

    def audit_context(self, system: str, user: str) -> dict:
        """Tokenize the runtime's native chat template without generating an answer."""
        root = self.base_url.removesuffix("/v1")
        prompt = self._render_prompt(system, user)
        tokens = self._request(root + "/tokenize", {
            "content": prompt, "add_special": True, "parse_special": True})["tokens"]
        reserve = int(self.deployment["sampling"]["max_tokens"])
        # A small conservative allowance covers runtime-specific final delimiters.
        required = len(tokens) + reserve + 32
        if required > self.deployment["context_length"]:
            raise ValueError(f"full prompt plus output reserve needs {required} tokens, "
                             f"context is {self.deployment['context_length']}")
        return {"rendered_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "prompt_tokens": len(tokens), "max_output_tokens": reserve,
                "delimiter_allowance": 32, "context_length": self.deployment["context_length"]}

    def _request(self, url, body):
        if self._transport is not None:
            return self._transport(url, body, self.timeout)
        request = urllib.request.Request(url, data=wire_bytes(body),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with self._opener.open(request, timeout=self.timeout) as response:
            return strict_json(response.read().decode("utf-8"))

    def identity(self, system, user, schema, tag):
        return {"cache_version": "e205-local-v2", "deployment": self.deployment,
                "system": system, "user": user, "schema": schema, "tag": tag,
                "ordered_schema_sha256": hashlib.sha256(wire_bytes(schema)).hexdigest()}

    def cache_path(self, system, user, schema, tag):
        return self.cache_dir / (digest(self.identity(system, user, schema, tag)) + ".json")

    def _read(self, path, identity, schema):
        envelope = strict_json(path.read_text(encoding="utf-8"))
        if envelope["request_sha256"] != digest(identity) or envelope["deployment"] != self.deployment:
            raise RuntimeError(f"cache provenance differs: {path.name}")
        record = envelope["result"]
        if envelope["result_sha256"] != digest(record):
            raise RuntimeError(f"cache content differs from its recorded hash: {path.name}")
        if record["model"] != self.model or record["backend"] != "llama.cpp-local":
            raise RuntimeError(f"cache model identity differs: {path.name}")
        validate_output(record["output"], schema)
        return Result(**record, cached=True)

    def complete_json(self, system, user, schema, tag):
        identity = self.identity(system, user, schema, tag)
        path = self.cache_path(system, user, schema, tag)
        if path.exists():
            return self._read(path, identity, schema)
        if not self.call:
            raise CacheMiss(f"{self.name}/{tag}: missing {path.name}")
        sampling = dict(self.deployment["sampling"])
        # These keys must never be supplied by a manifest and override the request.
        if set(sampling) & {"model", "messages", "response_format", "stream", "prompt", "json_schema",
                            "grammar", "n_predict", "ignore_eos", "stop", "tools", "tool_choice",
                            "functions", "function_call", "cache_prompt"}:
            raise ValueError("sampling options must not override task or model identity")
        body = {"model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "pact_output", "strict": True, "schema": schema}},
                "stream": False, **sampling}
        failures = []
        started = time.monotonic()
        ledger = self.cache_dir / ".attempts"
        ledger.mkdir(parents=True, exist_ok=True)
        key = digest(identity)
        previous = len(list(ledger.glob(f"{key}-*.json")))
        if previous >= self.retries + 1:
            raise RuntimeError(f"{self.name}/{tag}: persistent per-request attempt budget exhausted")
        for attempt in range(previous, self.retries + 1):
            if len(list(ledger.glob("*.json"))) >= self.max_attempts:
                raise RuntimeError("local inference attempt budget exhausted")
            publish_json(ledger / f"{key}-{attempt + 1}.json", {
                "request_sha256": key, "attempt": attempt + 1, "model": self.model,
                "tag": tag, "reserved_at_unix": time.time()})
            self.attempts += 1
            try:
                rendered_sha = None
                if self.transport_kind == "llama.cpp-native":
                    # Use exactly the template audited at deployment qualification;
                    # this avoids the OpenAI chat-response parser, not the schema.
                    prompt = self._render_prompt(system, user)
                    rendered_sha = hashlib.sha256(prompt.encode()).hexdigest()
                    native_sampling = {k: v for k, v in sampling.items()
                                       if k not in {"max_tokens", "chat_template_kwargs"}}
                    response = self._request(self.base_url.removesuffix("/v1") + "/completion", {
                        "prompt": prompt, "json_schema": schema, "stream": False, "cache_prompt": False,
                        "n_predict": sampling["max_tokens"], **native_sampling})
                    if response.get("stop") is not True or response.get("stop_type") != "eos":
                        raise ValueError(f"incomplete native generation: {response.get('stop_type')}")
                    content = response["content"]
                    input_tokens = int(response.get("tokens_evaluated", 0))
                    output_tokens = int(response.get("tokens_predicted", 0))
                else:
                    response = self._request(self.base_url + "/chat/completions", body)
                    choice = response["choices"][0]
                    if choice.get("finish_reason") != "stop":
                        raise ValueError(f"incomplete generation: {choice.get('finish_reason')}")
                    content = choice["message"]["content"]
                    usage = response.get("usage") or {}
                    input_tokens = int(usage.get("prompt_tokens", 0))
                    output_tokens = int(usage.get("completion_tokens", 0))
                if response.get("model") != self.model:
                    raise ValueError("server returned a different model identity")
                if response.get("truncated") or response.get("timings", {}).get("truncated"):
                    raise ValueError("server reported truncated input")
                output = strict_json(content)
                validate_output(output, schema)
                if input_tokens <= 0 or output_tokens <= 0:
                    raise ValueError("server did not return positive token accounting")
                if input_tokens + output_tokens > self.deployment["context_length"]:
                    raise ValueError("reported tokens exceed deployment context")
                result = Result(output=output, model=self.model, backend="llama.cpp-local",
                                input_tokens=input_tokens, output_tokens=output_tokens,
                                secs=round(time.monotonic() - started, 6), cost_usd=0.0,
                                cost_kind="local-no-api-charge", cached=False,
                                extra={"finish_reason": "stop", "attempts": attempt + 1,
                                      "failed_attempts": failures, "timings": response.get("timings"),
                                      "transport": self.transport_kind,
                                      "rendered_prompt_sha256": rendered_sha,
                                      "deployment_sha256": digest(self.deployment)})
                record = {k: v for k, v in result.__dict__.items() if k != "cached"}
                envelope = {"request_sha256": digest(identity), "deployment": self.deployment,
                            "result_sha256": digest(record), "result": record}
                try:
                    publish_json(path, envelope)
                except FileExistsError:
                    return self._read(path, identity, schema)
                return result
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                failure = {"attempt": attempt + 1, "error": str(error)[:500], "kind": type(error).__name__}
                failures.append(failure)
                if self.failure_log:
                    self.failure_log.parent.mkdir(parents=True, exist_ok=True)
                    with self.failure_log.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"request_sha256": digest(identity), "tag": tag,
                                                 "model": self.model, **failure}) + "\n")
        raise RuntimeError(f"{self.name}/{tag}: failed {len(failures)} bounded attempts: {failures[-1]['error']}")
