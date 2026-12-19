"""One inference interface for every model family in the study.

    be = get_backend("claude-opus-5-5")          # or "gpt-6-astra", "qwen3.8-27b", ...
    r = be.complete_json(system, user, schema, tag="risk")
    r.output, r.secs, r.cost_usd, r.cost_kind, r.input_tokens, r.output_tokens, r.cached

Backends
  claude-code       `claude -p` on the Claude subscription (no API billing); the existing
                    cache keys are kept, so every Stage A-C output is reused as-is
  anthropic-api     Anthropic SDK (API billing)
  codex-cli         pinned ChatGPT subscription adapter; cache replay is available,
                    production inference requires an audited tool-isolation implementation
  openai-compat     any OpenAI-compatible /chat/completions endpoint: OpenAI (GPT family),
                    NVIDIA NIM (Nemotron), vLLM / SGLang / Ollama servers (Qwen, Nemotron
                    open weights). Plain HTTP via urllib: no extra dependency

Model entries live in ``configs/models.json``. Model ids and prices are NOT guessed: an entry
with ``model_id: null`` refuses to run until it is filled in (or set via the environment
variable PACT_MODEL_ID_<NAME>, e.g. PACT_MODEL_ID_GPT_6_ASTRA). Prices left null are
recorded as cost_kind "unknown", never as zero. API keys are read from the environment
variable the entry names; they are never written to files or logs.

Every backend shares one disk cache (runs/llm_cache), keyed by backend, model, parameters,
prompt version, tag, prompts and schema, so a re-run never re-bills.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from dataclasses import dataclass, field
from pathlib import Path

from .data import ROOT
from .estimators import llm as L

CONFIG = ROOT / "configs" / "models.json"


@dataclass
class Result:
    output: dict
    model: str
    backend: str
    input_tokens: int = 0
    output_tokens: int = 0
    secs: float | None = None
    cost_usd: float | None = None
    cost_kind: str = "unknown"  # billed | notional | unknown
    cached: bool = False
    extra: dict = field(default_factory=dict)


class Backend:
    name: str
    model: str

    def complete_json(self, system: str, user: str, schema: dict, tag: str) -> Result:  # pragma: no cover
        raise NotImplementedError


# ------------------------------------------------------------------ Claude
class ClaudeBackend(Backend):
    """Wraps ``_ClaudeJSON`` so the Stage A-C cache entries keep hitting."""

    def __init__(self, name: str, model: str, backend: str = "claude-code", effort: str = "high",
                 price=None, runner=None, client=None, cache_dir: Path | None = None):
        self.name, self.model, self.price = name, model, price
        self._j = L._ClaudeJSON(model=model, effort=effort, workers=1, backend=backend, runner=runner, client=client,
                                cache_dir=cache_dir)

    def complete_json(self, system, user, schema, tag):
        o = self._j.call(system, user, schema, tag)
        u = o.get("_usage", {})
        out = {k: v for k, v in o.items() if not k.startswith("_")}
        if self._j.backend == "claude-code":
            cost, kind = u.get("notional_usd"), "notional"
        elif self.price:
            cost, kind = u.get("input", 0) * self.price[0] / 1e6 + u.get("output", 0) * self.price[1] / 1e6, "billed"
        else:
            cost, kind = None, "unknown"
        return Result(out, self.model, self._j.backend, u.get("input", 0), u.get("output", 0), u.get("secs"),
                      cost, kind, bool(o.get("_cached")))


    def cache_path(self, system, user, schema, tag):
        j = self._j
        fields = [j.backend, j.model, j.effort, L.PROMPT_VERSION, tag, system, user, schema]
        return j.cache_dir / _cache_filename(fields)


# ------------------------------------------------------------------ OpenAI-compatible
_THINK = re.compile(r"<think>.*?</think>", re.S)


def extract_json(text: str) -> dict:
    """Parse the JSON object in a reply: strips <think> blocks and ``` fences."""
    t = _THINK.sub("", text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("{"), t.rfind("}")
        if a < 0 or b <= a:
            raise
        return json.loads(t[a:b + 1])


def validate(obj, schema: dict, path: str = "$") -> None:
    """Minimal structural check against our own schemas (objects, required keys, numbers, arrays)."""
    ty = schema.get("type")
    if ty == "object":
        if not isinstance(obj, dict):
            raise ValueError(f"{path}: expected object")
        for k in schema.get("required", []):
            if k not in obj:
                raise ValueError(f"{path}: missing '{k}'")
        for k, sub in schema.get("properties", {}).items():
            if k in obj:
                validate(obj[k], sub, f"{path}.{k}")
    elif ty == "number" and (isinstance(obj, bool) or not isinstance(obj, (int, float))):
        raise ValueError(f"{path}: expected number")
    elif ty == "integer" and (isinstance(obj, bool) or not isinstance(obj, int)):
        raise ValueError(f"{path}: expected integer")
    elif ty == "string" and not isinstance(obj, str):
        raise ValueError(f"{path}: expected string")
    elif ty == "array":
        if not isinstance(obj, list):
            raise ValueError(f"{path}: expected array")
        for i, x in enumerate(obj):
            validate(x, schema.get("items", {}), f"{path}[{i}]")


def _http_post(url: str, body: dict, headers: dict, timeout: int) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def local_http_post(url: str, body: dict, headers: dict, timeout: int) -> dict:
    """Direct loopback HTTP with no proxy and no redirect handling."""
    endpoint = urlsplit(url)
    if endpoint.scheme != "http" or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise RuntimeError("Local transport requires a loopback HTTP endpoint")
    connection = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=timeout)
    try:
        connection.request("POST", endpoint.path, json.dumps(body).encode(), headers)
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Local endpoint HTTP status {response.status}")
            return json.loads(response.read())
    finally:
        connection.close()


class OpenAICompatBackend(Backend):
    def __init__(self, name: str, model: str, base_url: str, api_key_env: str | None = None,
                 structured: str = "json_schema", params: dict | None = None, price=None,
                 timeout: int = 300, retries: int = 2, transport=None, cache_dir: Path | None = None):
        if structured not in ("json_schema", "json_object", "prompt"):
            raise ValueError("structured must be json_schema | json_object | prompt")
        self.name, self.model, self.base_url = name, model, base_url.rstrip("/")
        self.api_key_env, self.structured, self.params = api_key_env, structured, params or {}
        self.price, self.timeout, self.retries = price, timeout, retries
        self.transport = transport or _http_post
        self.cache_dir = cache_dir or L.CACHE

    def _body(self, system, user, schema):
        sys = system
        if self.structured != "json_schema":
            sys += "\n\nReply with ONE JSON object only, matching this JSON Schema:\n" + json.dumps(schema)
        body = {"model": self.model, "messages": [{"role": "system", "content": sys}, {"role": "user", "content": user}],
                **self.params}
        if self.structured == "json_schema":
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "pact_output", "schema": schema, "strict": True}}
        elif self.structured == "json_object":
            body["response_format"] = {"type": "json_object"}
        return body

    def cache_path(self, system, user, schema, tag):
        fields = ["openai-compat", self.base_url, self.model, self.structured, self.params,
                  L.PROMPT_VERSION, tag, system, user, schema]
        return self.cache_dir / _cache_filename(fields)

    def complete_json(self, system, user, schema, tag):
        path = self.cache_path(system, user, schema, tag)
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            return Result(**{**d, "cached": True})
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            k = os.environ.get(self.api_key_env)
            if not k:
                raise RuntimeError(f"{self.name}: environment variable {self.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {k}"
        body, last = self._body(system, user, schema), None
        for attempt in range(self.retries + 1):
            t0 = time.time()
            try:
                resp = self.transport(f"{self.base_url}/chat/completions", body, headers, self.timeout)
                secs = time.time() - t0
                msg = resp["choices"][0]["message"]
                out = extract_json(msg.get("content") or "")
                validate(out, schema)
                break
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as err:
                last = err
                if isinstance(err, urllib.error.HTTPError) and err.code == 429:
                    time.sleep(min(60, 5 * 2 ** attempt))
        else:
            raise RuntimeError(f"{self.name}: failed after {self.retries + 1} attempts: {last}")
        u = resp.get("usage") or {}
        it, ot = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        cost, kind = ((it * self.price[0] + ot * self.price[1]) / 1e6, "billed") if self.price else (None, "unknown")
        r = Result(out, resp.get("model", self.model), "openai-compat", it, ot, round(secs, 2), cost, kind, False,
                   {"finish_reason": resp["choices"][0].get("finish_reason")})
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({k: v for k, v in r.__dict__.items() if k != "cached"}), encoding="utf-8")
        return r


def _cache_filename(fields):
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest() + ".json"


# ------------------------------------------------------------------ registry
def load_config(path: Path = CONFIG) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["models"]


def get_backend(name: str, config: dict | None = None, **kw) -> Backend:
    cfg = (config or load_config()).get(name)
    if cfg is None:
        raise KeyError(f"unknown model '{name}'; see {CONFIG}")
    env_id = os.environ.get("PACT_MODEL_ID_" + re.sub(r"[^A-Z0-9]", "_", name.upper()))
    model_id = env_id or cfg.get("model_id")
    if not model_id:
        raise RuntimeError(f"{name}: model_id is not set. Fill it in {CONFIG.name} from the provider's model list, "
                           f"or set PACT_MODEL_ID_{re.sub(r'[^A-Z0-9]', '_', name.upper())}")
    price = tuple(cfg["price_per_mtok"]) if cfg.get("price_per_mtok") else None
    if cfg["backend"] in ("claude-code", "anthropic-api"):
        return ClaudeBackend(name, model_id, "claude-code" if cfg["backend"] == "claude-code" else "api",
                             cfg.get("effort", "high"), price, **kw)
    if cfg["backend"] == "codex-cli":
        from .codex_backend import CodexCLIBackend
        if price or cfg.get("api_key_env"):
            raise RuntimeError("codex-cli cannot use paid API credentials or price profiles")
        manifest_env = cfg.get("deployment_manifest_env")
        manifest_path = os.environ.get(manifest_env or "")
        if not manifest_path:
            raise RuntimeError(f"{name}: deployment manifest required via {manifest_env}")
        declaration = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        return CodexCLIBackend(name, model_id, declaration, **kw)
    if cfg["backend"] == "openai-compat":
        base = os.environ.get(cfg.get("base_url_env") or "", "") or cfg["base_url"]
        backend = OpenAICompatBackend(name, model_id, base, cfg.get("api_key_env"), cfg.get("structured", "json_schema"),
                                      cfg.get("params"), price, **kw)
        manifest_env = cfg.get("deployment_manifest_env")
        if manifest_env:
            path = os.environ.get(manifest_env)
            if not path:
                raise RuntimeError(f"{name}: deployment manifest required via {manifest_env}")
            raw = Path(path).read_bytes()
            declaration = json.loads(raw)
            if (declaration.get("served_model") != model_id or
                    not re.fullmatch(r"[a-f0-9]{64}", str(declaration.get("weights_sha256"))) or
                    not declaration.get("runtime") or not declaration.get("context")):
                raise RuntimeError(f"{name}: incompatible deployment manifest")
            backend.deployment_sha256 = hashlib.sha256(raw).hexdigest()
        return backend
    raise ValueError(f"{name}: unknown backend {cfg['backend']}")


# ------------------------------------------------------------------ tasks (same prompts for every model)
def risk_request(e):
    return L.RISK_SYSTEM, L._traj(e), L._risk_schema(), "risk"


def direct_request(e, policy_text):
    return (L.POLICY_SYSTEM, f"<policy>\n{policy_text}\n</policy>\n\n{L._traj(e)}",
            L._intervention_schema(), "direct")


def verifier_request(e, tp):
    from . import rare_verifier as RV
    return RV.SYSTEM, RV.user_prompt(e, tp), RV.schema(tp), f"verify-pred/{RV.PROMPT_VERSION}"


def task_risk(be: Backend, e) -> Result:
    return be.complete_json(*risk_request(e))


def task_direct(be: Backend, e, policy_text: str) -> Result:
    return be.complete_json(*direct_request(e, policy_text))


def task_verify(be: Backend, e, tp: dict) -> Result:
    return be.complete_json(*verifier_request(e, tp))
