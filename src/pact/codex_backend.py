"""E201: cache-first Codex CLI adapter with an explicit live-isolation gate.

The tested command contract is not a declaration that this host can perform
scientific inference.  The inspected CLI cannot yet prove an empty tool surface
and absence of managed instructions; production subprocess inference therefore
fails closed. Injected runners are for synthetic engineering tests only and their
cache entries are permanently identified as simulated.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time

from jsonschema import Draft202012Validator

from .backends import Backend, Result
from .data import ROOT
from .estimators import llm as L
from .local_backend import CacheMiss, canonical_bytes, digest, publish_json, strict_json, wire_bytes
from .protocol_integrity import confirmation_lock

CACHE_VERSION = "pact-codex-cli-v1"
MANIFEST_FORMAT = "pact-codex-deployment-v1"
NORMALIZATION = "categorical-positive-mass-v1"
ISOLATION_BLOCKER = (
    "Live Codex inference is not qualified: the inspected CLI has no verified "
    "enforcement of a tool-free request and absence of ambient managed context. "
    "Read-only mode is not a no-read boundary. A new audited implementation is "
    "required; a manifest assertion cannot enable live execution."
)


class CodexError(RuntimeError):
    """A response or deployment is incompatible with E201."""


class LiveInferenceBlocked(CodexError):
    """No verified isolation mechanism permits production model invocation."""


class QuotaExhausted(CodexError):
    """An observed quota error stops this cache's attempt budget persistently."""


class ModelIdentityError(CodexError):
    """The CLI reported a model other than the frozen exact identifier."""


class ToolUseError(CodexError):
    """A tool/action item appeared in the supposedly inert inference stream."""


class AttemptBudgetExceeded(CodexError):
    """An interrupted or failed attempt also consumes the bounded budget."""


def _sha(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def validate_deployment(declaration: dict, model: str) -> dict:
    """Validate identity pins, not model entitlement or successful inference."""
    required = {"format", "model_id", "cli_version", "cli_sha256", "catalog_sha256",
                "auth_mode", "reasoning_effort"}
    if not isinstance(declaration, dict) or set(declaration) != required:
        raise ValueError(f"Codex deployment needs exactly {sorted(required)}")
    if declaration["format"] != MANIFEST_FORMAT or declaration["model_id"] != model:
        raise ValueError("Codex deployment format or model identity mismatch")
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,159}", model):
        raise ValueError("An exact model catalog identifier is required")
    if declaration["auth_mode"] != "chatgpt":
        raise ValueError("E201 permits ChatGPT subscription auth only; API fallback is disabled")
    if not isinstance(declaration["cli_version"], str) or not declaration["cli_version"].strip():
        raise ValueError("Pin the inspected CLI version")
    if declaration["reasoning_effort"] not in {"none", "minimal", "low", "medium", "high", "xhigh"}:
        raise ValueError("Pin a reasoning effort supported by the exact model catalog entry")
    for key in ("cli_sha256", "catalog_sha256"):
        if not isinstance(declaration[key], str) or not re.fullmatch(r"[a-f0-9]{64}", declaration[key]):
            raise ValueError(f"{key} must pin the observed bytes")
    return strict_json(canonical_bytes(declaration).decode())


def validate_model_identity(identity: dict) -> dict:
    """Validate an exported E201 identity, without asserting access or origin."""
    fields = {"model", "backend", "deployment", "cache_version", "normalization", "simulated"}
    if not isinstance(identity, dict) or set(identity) != fields:
        raise ValueError("A complete E201 model_identity() document is required")
    if (identity["backend"] != "codex-cli" or identity["cache_version"] != CACHE_VERSION
            or identity["normalization"] != NORMALIZATION or type(identity["simulated"]) is not bool):
        raise ValueError("Incompatible E201 identity or missing explicit simulation status")
    validate_deployment(identity["deployment"], identity["model"])
    return strict_json(canonical_bytes(identity).decode())


def validate_and_normalize(output: dict, schema: dict) -> tuple[dict, list[dict]]:
    """Validate full JSON Schema and normalize declared task probabilities.

    Only categorical severity/intervention masses are divided by their sum.
    Domain and driver probabilities remain independent Bernoulli marginals.
    Zero mass, booleans, NaN, infinity and values outside [0,1] are errors.
    The original output and normalization record are retained in the cache.
    Compiler fields outside these task roots keep their ordinary schema meaning.
    """
    Draft202012Validator.check_schema(schema)
    errors = sorted(Draft202012Validator(schema).iter_errors(output), key=lambda e: str(e.json_path))
    if errors:
        error = errors[0]
        # Do not echo arbitrary model text or credentials into public diagnostics.
        raise ValueError(f"JSON Schema violation at {error.json_path}: {error.validator}")
    normalized = strict_json(canonical_bytes(output).decode())
    if not isinstance(normalized, dict):
        raise ValueError("E201 tasks require an object response")
    changes = []
    for key in ("severity", "severity_band", "probs", "domains", "drivers"):
        if key not in normalized:
            continue
        values = normalized[key]
        if not isinstance(values, dict) or not values:
            raise ValueError(f"$.{key}: expected nonempty probability object")
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
               for v in values.values()):
            raise ValueError(f"$.{key}: probability must be finite and in [0,1]")
        if key in ("severity", "severity_band", "probs"):
            mass = math.fsum(values.values())
            if mass <= 0:
                raise ValueError(f"$.{key}: categorical probabilities have zero mass")
            normalized[key] = {name: value / mass for name, value in values.items()}
            changes.append({"path": f"$.{key}", "input_mass": mass,
                            "operation": "divide_by_input_mass", "changed": mass != 1.0})
    if "rationale" in normalized and not normalized["rationale"].strip():
        raise ValueError("$.rationale: expected nonempty text")
    return normalized, changes


def child_environment() -> dict:
    """Pass unchanged OS/auth location values, never API credentials or endpoints."""
    names = {"PATH", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
             "SYSTEMROOT", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "TMP", "TEMP", "TMPDIR",
             "LANG", "LC_ALL", "CODEX_HOME"}
    return {key: value for key, value in os.environ.items() if key in names}


def run_tree_timeout(cmd, *, input, env, timeout, cwd):
    """Run without a shell, killing the whole process tree on timeout/interruption."""
    options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
               else {"start_new_session": True})
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding="utf-8", env=env, cwd=cwd, **options)
    try:
        stdout, stderr = process.communicate(input, timeout=timeout)
    except BaseException:
        if os.name == "nt":
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True,
                               timeout=10, check=False)
            finally:
                if process.poll() is None:
                    process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream:
                    stream.close()
        raise
    return subprocess.CompletedProcess(cmd, process.returncode, stdout, stderr)


_QUOTA = re.compile(r"quota[_ -]?(?:exceeded|exhausted)|usage limit|insufficient_quota|"
                    r"usage_limit_reached|rate_limit_exceeded|hit your.*limit", re.I)


def parse_events(stdout: str, stderr: str, model: str) -> tuple[dict, dict]:
    """Accept a single completed model turn; reject tools and ambiguous identity."""
    events = [strict_json(line) for line in stdout.splitlines() if line.strip()]
    if not all(isinstance(event, dict) for event in events):
        raise ValueError("CLI events must be JSON objects")
    # Errors may precede completion, and a nonzero process can still emit JSONL.
    error_records = [event for event in events if event.get("type") in {"error", "turn.failed"}]
    if _QUOTA.search(stderr) or any(_QUOTA.search(json.dumps(event)) for event in error_records):
        raise QuotaExhausted("Codex quota/usage limit reached; no retry or provider fallback")
    if error_records:
        raise CodexError("Codex emitted an error or failed turn")
    reported = set(re.findall(r"^model:\s*([^\s]+)\s*$", stderr, re.M))
    completed, messages = [], []
    for event in events:
        kind = event.get("type")
        if event.get("model") is not None:
            reported.add(event["model"])
        if kind == "turn.completed":
            completed.append(event)
        elif kind in {"thread.started", "turn.started"}:
            pass
        elif kind in {"item.started", "item.updated", "item.completed"}:
            item = event.get("item", {})
            if item.get("type") not in {"agent_message", "reasoning"}:
                raise ToolUseError("CLI emitted a tool/action item")
            if kind == "item.completed" and item.get("type") == "agent_message":
                messages.append(item.get("text"))
        else:
            raise CodexError("Unrecognized CLI event; requalify the pinned runtime")
    if reported != {model}:
        raise ModelIdentityError("CLI model is missing or differs from the frozen identifier")
    if len(completed) != 1 or not messages or not isinstance(messages[-1], str):
        raise CodexError("CLI did not produce one complete final response")
    usage = completed[0].get("usage")
    if not isinstance(usage, dict) or any(type(usage.get(key)) is not int or usage[key] < 0
                                         for key in ("input_tokens", "output_tokens")):
        raise ValueError("CLI token usage is absent or malformed")
    for key in ("cached_input_tokens", "reasoning_output_tokens"):
        if key in usage and (type(usage[key]) is not int or usage[key] < 0):
            raise ValueError("CLI token usage is malformed")
    return strict_json(messages[-1]), usage


class CodexCLIBackend(Backend):
    """Pinned subscription CLI adapter; synthetic runners never masquerade as live."""
    backend = "codex-cli"

    def __init__(self, name: str, model: str, deployment: dict, *, cache_dir: Path | None = None,
                 call=False, timeout=300, retries=1, max_attempts=1000, runner=None, executable="codex"):
        self.name, self.model = name, model
        self.deployment = validate_deployment(deployment, model)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else ROOT / "runs/codex_cache"
        if self.cache_dir.resolve() == L.CACHE.resolve() or L.CACHE.resolve() in self.cache_dir.resolve().parents:
            raise ValueError("Codex responses must not enter the historical Claude archive")
        if type(retries) is not int or not 0 <= retries <= 2 or not 0 < timeout <= 600:
            raise ValueError("Invalid bounded retry or timeout setting")
        if type(max_attempts) is not int or max_attempts < 0:
            raise ValueError("max_attempts must be a nonnegative integer")
        self.call, self.timeout, self.retries, self.max_attempts = call, timeout, retries, max_attempts
        self.runner, self.executable = runner, executable
        self.attempts = 0

    @property
    def simulated(self):
        return self.runner is not None

    def model_identity(self):
        return {"model": self.model, "backend": self.backend, "deployment": self.deployment, "cache_version": CACHE_VERSION,
                "normalization": NORMALIZATION, "simulated": self.simulated}

    def identity(self, system, user, schema, tag):
        return {**self.model_identity(), "prompt_version": L.PROMPT_VERSION, "system": system,
                "user": user, "schema": schema, "ordered_schema_sha256": hashlib.sha256(wire_bytes(schema)).hexdigest(),
                "tag": tag}

    def cache_path(self, system, user, schema, tag):
        return self.cache_dir / (digest(self.identity(system, user, schema, tag)) + ".json")

    def _read(self, path, identity, schema):
        envelope = strict_json(path.read_text(encoding="utf-8"))
        if envelope.get("request_sha256") != digest(identity) or envelope.get("identity") != self.model_identity():
            raise CodexError("Cached Codex request/deployment identity differs")
        record = envelope["result"]
        if digest(record) != envelope.get("result_sha256"):
            raise CodexError("Cached Codex result checksum differs")
        if record["model"] != self.model or record["backend"] != self.backend:
            raise ModelIdentityError("Cached Codex model/backend identity differs")
        normalized, changes = validate_and_normalize(envelope["raw_output"], schema)
        if normalized != record["output"] or changes != record["extra"]["normalization"]:
            raise CodexError("Cached raw response differs from validated output")
        if record["extra"].get("simulated") != self.simulated:
            raise CodexError("Synthetic and live Codex caches cannot be interchanged")
        return Result(**{**record, "cached": True})

    def _command(self, executable, workspace, control, schema):
        schema_path, system_path, answer_path = control / "schema.json", control / "instructions.txt", control / "answer.json"
        schema_path.write_bytes(wire_bytes(schema))
        overrides = {
            "model_provider": "openai", "forced_login_method": "chatgpt", "approval_policy": "never",
            "model_reasoning_effort": self.deployment["reasoning_effort"], "web_search": "disabled",
            "project_doc_max_bytes": 0, "project_doc_fallback_filenames": [], "mcp_servers": {},
            "apps._default.enabled": False, "plugins._default.enabled": False,
            "agents.enabled": False, "skills.bundled.enabled": False, "skills.include_instructions": False,
            "history.persistence": "none", "shell_environment_policy.inherit": "none",
            "model_instructions_file": str(system_path),
        }
        for feature in ("shell_tool", "shell_snapshot", "apps", "plugins", "browser_use", "browser_use_external",
                        "computer_use", "in_app_browser", "image_generation", "view_image", "multi_agent",
                        "multi_agent_v2", "memories", "hooks", "skill_search", "skill_mcp_dependency_install",
                        "code_mode", "code_mode_host", "workspace_dependencies"):
            overrides[f"features.{feature}"] = False
        command = [executable, "exec", "--strict-config", "--ignore-user-config", "--ignore-rules", "--ephemeral",
                   "--skip-git-repo-check", "--sandbox", "read-only", "--color", "never", "--json",
                   "--model", self.model, "--cd", str(workspace), "--output-schema", str(schema_path),
                   "--output-last-message", str(answer_path)]
        for key, value in overrides.items():
            command.extend(["-c", key + "=" + json.dumps(value)])
        command.append("-")
        return command, system_path, answer_path

    def _execute(self, system, user, schema):
        executable = shutil.which(self.executable)
        if executable is None:
            raise CodexError("Codex CLI executable is missing")
        if _sha(Path(executable)) != self.deployment["cli_sha256"]:
            raise CodexError("Codex executable bytes differ from the pinned deployment")
        # No editable deployment field or environment variable can override this.
        if self.runner is None:
            raise LiveInferenceBlocked(ISOLATION_BLOCKER)
        env = child_environment()
        with tempfile.TemporaryDirectory(prefix="pact-codex-") as tmp:
            root = Path(tmp)
            workspace, control = root / "empty", root / "control"
            workspace.mkdir()
            control.mkdir()
            command, system_path, answer_path = self._command(executable, workspace, control, schema)
            system_path.write_text(system, encoding="utf-8")
            proc = self.runner(command, input=user, env=env, timeout=self.timeout, cwd=workspace)
            if _QUOTA.search(proc.stderr or "") or (proc.returncode != 0 and _QUOTA.search(proc.stdout or "")):
                raise QuotaExhausted("Codex quota/usage limit reached; no retry or provider fallback")
            output, usage = parse_events(proc.stdout or "", proc.stderr or "", self.model)
            if proc.returncode != 0:
                raise CodexError("Codex exited unsuccessfully")
            if not answer_path.is_file() or strict_json(answer_path.read_text(encoding="utf-8")) != output:
                raise CodexError("Final response file is absent or differs from the event stream")
            return output, usage, {"event_sha256": hashlib.sha256(proc.stdout.encode()).hexdigest(),
                                   "stderr_sha256": hashlib.sha256(proc.stderr.encode()).hexdigest()}

    def complete_json(self, system, user, schema, tag):
        identity = self.identity(system, user, schema, tag)
        path = self.cache_path(system, user, schema, tag)
        if path.exists():
            return self._read(path, identity, schema)
        if not self.call:
            raise CacheMiss(f"{self.name}/{tag}: missing {path.name}")
        # Reject unqualified production before reserving any inference attempt.
        if self.runner is None:
            if shutil.which(self.executable) is None:
                raise CodexError("Codex CLI executable is missing")
            raise LiveInferenceBlocked(ISOLATION_BLOCKER)
        ledger = self.cache_dir / ".attempts"
        key = digest(identity)
        with confirmation_lock(ledger):
            if path.exists():
                return self._read(path, identity, schema)
            if (ledger / "quota-stop.json").exists():
                raise QuotaExhausted("The persistent Codex quota stop is active; no new calls")
            previous = len(list(ledger.glob(f"{key}-*-start.json")))
            if previous >= self.retries + 1:
                raise AttemptBudgetExceeded("Persistent Codex request attempt budget exhausted")
            failures = []
            for attempt in range(previous + 1, self.retries + 2):
                if len(list(ledger.glob("*-start.json"))) >= self.max_attempts:
                    raise AttemptBudgetExceeded("Persistent Codex total attempt budget exhausted")
                publish_json(ledger / f"{key}-{attempt}-start.json", {
                    "request_sha256": key, "attempt": attempt, "model": self.model,
                    "simulated": self.simulated, "started_at_unix": time.time()})
                self.attempts += 1
                started = time.monotonic()
                try:
                    raw, usage, evidence = self._execute(system, user, schema)
                    output, changes = validate_and_normalize(raw, schema)
                    result = Result(output=output, model=self.model, backend=self.backend,
                                    input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                                    secs=time.monotonic() - started, cost_usd=0.0,
                                    cost_kind="synthetic" if self.simulated else "subscription",
                                    extra={**evidence, "simulated": self.simulated,
                                           "normalization": changes, "normalization_version": NORMALIZATION,
                                           "cached_input_tokens": usage.get("cached_input_tokens", 0),
                                           "reasoning_output_tokens": usage.get("reasoning_output_tokens"),
                                           "additional_api_usd": 0.0, "attempt": attempt})
                    record = asdict(result)
                    publish_json(path, {"request_sha256": key, "identity": self.model_identity(),
                                        "raw_output": raw, "result": record, "result_sha256": digest(record)})
                    return result
                except BaseException as error:
                    kind = type(error).__name__
                    publish_json(ledger / f"{key}-{attempt}-failure.json", {
                        "request_sha256": key, "attempt": attempt, "error_class": kind,
                        "seconds": time.monotonic() - started, "simulated": self.simulated})
                    if isinstance(error, QuotaExhausted):
                        publish_json(ledger / "quota-stop.json", {"request_sha256": key, "attempt": attempt,
                                     "error_class": kind, "simulated": self.simulated})
                        raise
                    if isinstance(error, (KeyboardInterrupt, SystemExit, ModelIdentityError, ToolUseError,
                                          LiveInferenceBlocked)):
                        raise
                    if not isinstance(error, (CodexError, OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired)):
                        raise
                    failures.append(kind)
            raise CodexError(f"Codex failed {len(failures)} bounded attempts: {','.join(failures)}")
