"""Prospective, bounded E206 research continuation on one public hosted runner.

Execution is opt-in through the dedicated ci/e206-research branch. Qualification
is freshly repeated on this VM before a write-once preregistration; incomplete
collection is never scored. Child logs and original response caches stay private.
The separate export step emits only an explicit public bundle and public-key
encrypted original cache archives. No private decryption key is accepted here.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import gzip
import hashlib
import importlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e206_qualify as Q

MODELS = ("qwen", "ministral")
SOFT_SECONDS = 320 * 60
MAX_PUBLIC_BYTES = 10 * 1024 * 1024
MAX_PUBLIC_COMPRESSED = 1024 * 1024
MAX_PRIVATE_TOTAL = 2 * 1024 * 1024
PREFIX = "E206_RESEARCH_LOG_BUNDLE_V1"
CONTRACT = ".github/e206-private-custody.json"
CERTIFICATE = ".github/e206-research-recipient.pem"
HASH = re.compile(r"[0-9a-f]{64}")
RUN = re.compile(r"[0-9]+-[0-9]+")
ERROR_KINDS = {"ValueError", "RuntimeError", "TimeoutError", "OSError", "FileNotFoundError",
               "PermissionError", "ProtocolError", "CacheMiss", "ResearchStopped",
               "KeyboardInterrupt", "CalledProcessError", "TimeoutExpired", "CustodyError"}


class ResearchStopped(RuntimeError):
    """A fixed gate or resource limit prevented continuation."""


def error_kind(error):
    name = type(error).__name__
    return name if name in ERROR_KINDS else "OtherError"


def run_pipeline(phases):
    """Order-sensitive scientific gates; fake phase objects suffice for tests."""
    phases.mark("qualify")
    if phases.qualify() is not True:
        raise ResearchStopped("qualification-incomplete")
    phases.mark("prepare")
    phases.prepare()
    for name in MODELS:
        phases.mark("collect-" + name)
        if phases.collect(name) is not True:
            raise ResearchStopped("collection-incomplete")
    phases.mark("evaluate")
    phases.evaluate()
    phases.mark("select")
    phases.select()
    phases.mark("replay")
    phases.replay()
    phases.mark("complete")


def repository_sources(repo):
    # E206's actual preregistration also binds these orchestration files. This
    # separate pre-qualification record catches changes before prepare exists.
    files = [*(repo / "src/pact").rglob("*.py"), *(repo / "scripts").glob("*.py"),
             *(repo / "configs/e206/deployments").glob("*.json"),
             *(repo / ".github/scripts").glob("e206_*.py"),
             *(repo / ".github/workflows").glob("e206-*.yml")]
    files += [repo / p for p in (".github/e206-ci-assets.json", ".github/e206-ci-requirements.txt",
                               CONTRACT, CERTIFICATE, "registry/frozen/stageC_baselines.json")]
    return {p.relative_to(repo).as_posix(): Q.sha(p) for p in sorted(files)}


def child(command, *, repo, private_log, deadline):
    remaining = deadline - time.monotonic()
    if remaining < 45:
        raise ResearchStopped("soft-deadline")
    private_log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(repo / "src"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("OMP_WAIT_POLICY", None)
    with private_log.open("xb") as log:
        process = subprocess.Popen(command, cwd=repo, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=remaining - 40)
        except subprocess.TimeoutExpired:
            raise ResearchStopped("soft-deadline") from None
        finally:
            Q.stop(process)
    if code:
        # The child may have printed private model text. Do not forward its log
        # or exception message to stdout/stderr on this public repository.
        raise ResearchStopped("private-child-failed")


def sanitized_smoke(report):
    """Keep gate data, sanitizing only record extras before preregistration."""
    from pact.e206 import public_inference_record
    result = dict(report)
    result["records"] = []
    for record in report["records"]:
        row = dict(record)
        projected = public_inference_record(record["example_id"], record["task"], SimpleNamespace(
            input_tokens=record["input_tokens"], output_tokens=record["output_tokens"],
            secs=record["secs"], extra=record.get("extra", {})))
        row["extra"] = projected["extra"]
        # A qualifying report has only valid records. Error text is never a gate.
        row.pop("error", None)
        result["records"].append(row)
    return result


class Phases:
    def __init__(self, repo, work, run_id):
        self.repo, self.work, self.run_id = repo, work, run_id
        self.session = repo / "runs/e206/ci-research" / run_id
        self.qualification = self.session / "qualification"
        self.run = self.session / "exploration"
        self.prereg = self.session / "E206_local_preregistration.json"
        self.selection = self.session / "E206_local_selection.json"
        self.deadline = time.monotonic() + SOFT_SECONDS
        self.status = {"schema_version": "e206-ci-research-status-v1", "phase": "validate",
                       "completed": False, "research_started": False, "failure_kind": None,
                       "qualification_passed": False, "preregistered": False,
                       "models_complete": {name: False for name in MODELS}, "api_expenditure_usd": 0,
                       "confirmation": "blocked-no-fresh-lockbox", "run_id": run_id}

    def validate(self):
        if (os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("RUNNER_OS") != "Linux"
                or os.environ.get("GITHUB_REF") != "refs/heads/ci/e206-research"
                or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 12)):
            raise ResearchStopped("unapproved-execution-environment")
        release = dict(line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines() if "=" in line)
        if release.get("ID", "").strip('"') != "ubuntu" or release.get("VERSION_ID", "").strip('"') != "24.04" or os.cpu_count() != 4:
            raise ResearchStopped("unapproved-execution-environment")
        if self.work.exists() or self.session.exists():
            raise ResearchStopped("fresh-run-directory-required")
        if Q.output(["git", "diff", "--name-only", "HEAD"], self.repo):
            raise ResearchStopped("tracked-source-changed")
        ignored = subprocess.run(["git", "check-ignore", "--quiet", str(self.session)], cwd=self.repo,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        if ignored.returncode:
            raise ResearchStopped("research-workspace-must-be-ignored")
        # Missing custody pins or an invalid certificate stop before qualification
        # and, more importantly, before prepare or any AgentRisk model request.
        self.custody = importlib.import_module("e206_private_custody")
        self.contract = Q.read(self.repo / CONTRACT)
        pin = self.contract.get("recipient_certificate_sha256")
        if type(pin) is not str or not HASH.fullmatch(pin):
            raise ResearchStopped("missing-recipient-pin")
        self.custody.certificate_info(self.repo / CERTIFICATE, expected_cert_sha256=pin)
        self.spec = Q.read(self.repo / ".github/e206-ci-assets.json")
        if self.spec.get("threads") != 4 or self.spec.get("poll_zero") is not False or set(self.spec.get("models", {})) != set(MODELS):
            raise ResearchStopped("unapproved-model-specification")
        self.work.mkdir(parents=True)
        self.session.mkdir(parents=True)
        self.sources = repository_sources(self.repo)
        Q.write_new(self.session / "execution-source-binding.json", {
            "schema_version": "e206-ci-execution-source-v1", "run_id": self.run_id,
            "git_commit": Q.output(["git", "rev-parse", "HEAD"], self.repo), "files": self.sources,
            "soft_seconds": SOFT_SECONDS, "export_seconds_reserved": 1200,
            "recipient_certificate_sha256": pin, "worker_threads": 4})

    def check_sources(self):
        if repository_sources(self.repo) != self.sources:
            raise ResearchStopped("execution-source-changed")

    def mark(self, phase):
        self.check_sources()
        self.status["phase"] = phase
        # This line contains fixed state/model names only, never a child message.
        print(json.dumps({"phase": phase, "api_expenditure_usd": 0}), flush=True)

    def command(self, arguments, label):
        self.check_sources()
        child([sys.executable, "-u", *arguments], repo=self.repo,
              private_log=self.work / "private-logs" / (label + ".log"), deadline=self.deadline)
        self.check_sources()

    def qualify(self):
        self.command([str(self.repo / ".github/scripts/e206_qualify.py"), "--repo", str(self.repo),
                      "--work", str(self.work / "qualification"), "--execute"], "qualification")
        evidence = self.work / "qualification/evidence"
        report = Q.read(evidence / "qualification.json")
        if (report.get("eligible") is not True or report.get("completed") is not True
                or set(report.get("models", {})) != set(MODELS)
                or any(report["models"][name].get("passed") is not True
                       or report["models"][name].get("synthetic_cases") != 20
                       or report["models"][name].get("context_items") != 150
                       or report["models"][name].get("context_verifier_prompts") != 99 for name in MODELS)):
            return False
        if any(p.is_symlink() for p in evidence.rglob("*")):
            raise ResearchStopped("qualification-symlink")
        shutil.copytree(evidence, self.qualification)
        projections = {}
        for name in MODELS:
            original = evidence / "synthetic" / name / "report.json"
            copied = self.qualification / "synthetic" / name / "report.json"
            value = sanitized_smoke(Q.read(original))
            # Only the copied, not-yet-bound report changes; original bytes remain
            # in the qualification work area. Prepare reopens every raw cache.
            copied.write_text(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
            projections[name] = {"original_report_sha256": Q.sha(original), "bound_report_sha256": Q.sha(copied)}
        Q.write_new(self.qualification / "public-metadata-projection.json", {
            "schema_version": "e206-synthetic-metadata-projection-v1", "gate_fields_unchanged": True,
            "method": "e206-public-inference-metadata-v1", "models": projections})
        self.status["qualification_passed"] = True
        return True

    def prepare(self):
        self.command(["-m", "pact.e206", "prepare", "--deployments", str(self.qualification / "deployments"),
                      "--synthetic", str(self.qualification / "synthetic"), "--prereg", str(self.prereg),
                      "--run-dir", str(self.run)], "prepare")
        value = Q.read(self.prereg)
        if (len(value["provenance"]["item_ids"]) != 150 or len(value["provenance"]["verification_ids"]) != 99
                or value["inference_budget"]["required_per_model"] != 249
                or value["inference_budget"]["max_attempts_per_model"] != 498
                or value["inference_budget"]["timeout_seconds"] != 180):
            raise ResearchStopped("unexpected-preregistration-coverage")
        self.status["preregistered"] = True

    def collect(self, name):
        if not self.status["qualification_passed"] or not self.status["preregistered"]:
            raise ResearchStopped("research-before-freeze")
        self.check_sources()
        asset = self.spec["models"][name]
        model_file = self.work / "research-models" / asset["filename"]
        # Invoke the shared downloader in a child so curl's inherited file
        # descriptors, as well as Python exceptions, go to the private log.
        download_command = [sys.executable, "-c",
            "import json,sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
            "import e206_qualify as q; s=q.read(Path(sys.argv[2])); q.download(s['models'][sys.argv[3]],Path(sys.argv[4]))",
            str(self.repo / ".github/scripts"), str(self.repo / ".github/e206-ci-assets.json"), name, str(model_file)]
        child(download_command, repo=self.repo, private_log=self.work / "private-logs" / (name + "-download.log"),
              deadline=self.deadline)
        servers = list((self.work / "qualification/runtime").rglob("llama-server"))
        if len(servers) != 1 or Q.sha(servers[0]) != self.spec["runtime"]["binary_sha256"]:
            raise ResearchStopped("runtime-pin-changed")
        self.status["research_started"] = True
        try:
            self.command([str(self.repo / "scripts/e206_local_run.py"), "--phase", "collect", "--name", name,
                          "--model-file", str(model_file), "--server", str(servers[0]),
                          "--deployment", str(self.qualification / "deployments" / (name + ".json")),
                          "--prereg", str(self.prereg), "--run-dir", str(self.run),
                          "--runtime-dir", str(self.work / "private-runtime" / name),
                          "--timeout-seconds", str(max(1, min(21600, int(self.deadline - time.monotonic() - 45))))],
                         "collect-" + name)
        finally:
            model_file.unlink(missing_ok=True)
        complete = Q.read(self.run / name / "complete.json")
        passed = (complete.get("status") == "complete" and complete.get("n_risk") == 150
                  and complete.get("n_verify") == 99 and complete.get("preregistration_sha256") == Q.sha(self.prereg)
                  and len(complete.get("cache_sha256", {})) == 249)
        self.status["models_complete"][name] = passed
        return passed

    def evaluate(self):
        if not all(self.status["models_complete"].values()):
            raise ResearchStopped("both-models-required-before-scoring")
        self.command(["-m", "pact.e206", "evaluate", "--prereg", str(self.prereg),
                      "--run-dir", str(self.run), "--out", str(self.run / "report.json")], "evaluate")

    def select(self):
        self.command(["-m", "pact.e206", "select", "--prereg", str(self.prereg), "--run-dir", str(self.run),
                      "--report", str(self.run / "report.json"), "--out", str(self.selection)], "select")

    def replay(self):
        self.command([str(self.repo / "scripts/replay_e206_numeric.py"), "--prereg", str(self.prereg),
                      "--report", str(self.run / "report.json"), "--out", str(self.session / "numeric-replay.json")], "replay")
        self.status["completed"] = True


def public_paths(session):
    paths = [session / name for name in ("execution-source-binding.json", "research-status.json",
        "custody-receipts.json", "cache-inventory.json", "runtime-summary.json", "E206_local_preregistration.json",
        "E206_local_selection.json", "numeric-replay.json")]
    paths += [session / "exploration" / name for name in
              ("report.json", "numeric-responses.json", "evaluation-complete.json")]
    paths += [session / "qualification" / name for name in
              ("environment.json", "assets.json", "sources.json", "downloads.json", "qualification.json",
               "public-metadata-projection.json")]
    for name in MODELS:
        paths += [session / "qualification/deployments" / (name + suffix) for suffix in (".json", "-context.json")]
        paths += [session / "qualification/synthetic" / name / filename for filename in ("manifest.json", "report.json")]
    return paths


def public_bundle(repo, session, pending=None):
    """Validate and encode existing files plus staged metadata before publication."""
    pending = pending or {}
    if not set(pending).issubset(set(public_paths(session))):
        raise ResearchStopped("pending-public-path-outside-allowlist")
    files = {}
    for path in public_paths(session):
        if not path.exists() and path not in pending:
            continue
        if path.is_symlink() or path.resolve() != path.absolute():
            raise ResearchStopped("public-artifact-symlink")
        value = (pending[path] if path in pending else path.read_bytes()).decode("utf-8")
        reject_private_fields(json.loads(value))
        files[path.relative_to(repo).as_posix()] = value
    manifest = {"schema_version": "e206-public-numeric-artifact-v1", "raw_response_files_included": False,
                "private_keys_included": False, "files": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()}}
    files[(session / "public-artifact-manifest.json").relative_to(repo).as_posix()] = json.dumps(manifest, sort_keys=True)
    raw = json.dumps({"schema_version": "e206-public-numeric-log-v1", "files": files},
                     sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    if len(raw) > MAX_PUBLIC_BYTES:
        raise ResearchStopped("public-plain-size-limit")
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    if len(compressed) > MAX_PUBLIC_COMPRESSED:
        raise ResearchStopped("public-compressed-size-limit")
    encoded = base64.b64encode(compressed).decode("ascii")
    chunks = [encoded[i:i + Q.LOG_CHUNK_CHARS] for i in range(0, len(encoded), Q.LOG_CHUNK_CHARS)]
    meta = {"schema_version": "e206-public-numeric-log-v1", "encoding": "gzip+base64",
            "sha256": hashlib.sha256(compressed).hexdigest(), "uncompressed_sha256": hashlib.sha256(raw).hexdigest(),
            "compressed_bytes": len(compressed), "uncompressed_bytes": len(raw), "chunks": len(chunks),
            "chunk_chars": Q.LOG_CHUNK_CHARS, "files": len(files)}
    lines = [PREFIX + " BEGIN " + json.dumps(meta, sort_keys=True, separators=(",", ":"))]
    lines += [f"{PREFIX} CHUNK {i:04d}/{len(chunks):04d} {value}" for i, value in enumerate(chunks, 1)]
    lines += [PREFIX + " END " + meta["sha256"]]
    return "\n".join(lines) + "\n"


def reject_private_fields(value):
    """Defense in depth for known raw-response/error fields inside safe paths."""
    if isinstance(value, dict):
        for key, child_value in value.items():
            if key in {"formatted_interaction", "proposed_action", "rationale", "error", "message",
                       "authorization", "raw_response", "raw_output"} and isinstance(child_value, (str, list)):
                raise ResearchStopped("private-text-in-public-artifact")
            reject_private_fields(child_value)
    elif isinstance(value, list):
        for child_value in value:
            reject_private_fields(child_value)


def decode_public_bundle(log_text):
    """Recover byte-exact public files, refusing corrupt, oversized or extra paths."""
    starts, chunks, ends = [], [], []
    for line in log_text.splitlines():
        begin = re.search(r"\b" + PREFIX + r" BEGIN (\{.*\})$", line)
        chunk = re.search(r"\b" + PREFIX + r" CHUNK (\d{4})/(\d{4}) ([A-Za-z0-9+/=]+)$", line)
        end = re.search(r"\b" + PREFIX + r" END ([0-9a-f]{64})$", line)
        if begin:
            starts.append(json.loads(begin.group(1)))
        if chunk:
            chunks.append((int(chunk.group(1)), int(chunk.group(2)), chunk.group(3)))
        if end:
            ends.append(end.group(1))
    if len(starts) != 1 or len(ends) != 1:
        raise ResearchStopped("incomplete-public-bundle")
    meta = starts[0]
    if (meta.get("schema_version") != "e206-public-numeric-log-v1" or meta.get("encoding") != "gzip+base64"
            or meta.get("chunk_chars") != Q.LOG_CHUNK_CHARS):
        raise ResearchStopped("invalid-public-bundle")
    caps = {"compressed_bytes": MAX_PUBLIC_COMPRESSED, "uncompressed_bytes": MAX_PUBLIC_BYTES,
            "chunks": 500, "files": 50}
    if any(type(meta.get(key)) is not int or not 1 <= meta[key] <= maximum for key, maximum in caps.items()):
        raise ResearchStopped("oversized-public-bundle")
    if (len(chunks) != meta["chunks"] or [i for i, _, _ in chunks] != list(range(1, len(chunks) + 1))
            or any(total != meta["chunks"] or not 1 <= len(data) <= Q.LOG_CHUNK_CHARS for _, total, data in chunks)
            or any(len(data) != Q.LOG_CHUNK_CHARS for _, _, data in chunks[:-1])):
        raise ResearchStopped("incomplete-public-chunks")
    compressed = base64.b64decode("".join(data for _, _, data in chunks), validate=True)
    if (len(compressed) != meta["compressed_bytes"] or hashlib.sha256(compressed).hexdigest() != meta.get("sha256")
            or ends[0] != meta["sha256"]):
        raise ResearchStopped("public-compressed-hash-mismatch")
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        raw = stream.read(MAX_PUBLIC_BYTES + 1)
    if len(raw) != meta["uncompressed_bytes"] or hashlib.sha256(raw).hexdigest() != meta.get("uncompressed_sha256"):
        raise ResearchStopped("public-plain-hash-mismatch")
    payload = json.loads(raw)
    files = payload.get("files")
    if payload.get("schema_version") != "e206-public-numeric-log-v1" or not isinstance(files, dict) or len(files) != meta["files"]:
        raise ResearchStopped("invalid-public-file-manifest")
    run_ids = set()
    for name, value in files.items():
        path = PurePosixPath(name)
        if (not isinstance(value, str) or path.is_absolute() or ".." in path.parts or "\\" in name
                or len(path.parts) < 5 or path.parts[:3] != ("runs", "e206", "ci-research")
                or not RUN.fullmatch(path.parts[3]) or path.as_posix() != name):
            raise ResearchStopped("invalid-public-path")
        run_ids.add(path.parts[3])
    if len(run_ids) != 1:
        raise ResearchStopped("mixed-public-runs")
    session = Path("runs/e206/ci-research") / next(iter(run_ids))
    manifest_path = (session / "public-artifact-manifest.json").as_posix()
    allowed = {p.as_posix() for p in public_paths(session)} | {manifest_path}
    if not set(files).issubset(allowed) or manifest_path not in files:
        raise ResearchStopped("public-path-outside-allowlist")
    manifest = json.loads(files[manifest_path])
    expected = manifest.get("files", {})
    if (manifest.get("schema_version") != "e206-public-numeric-artifact-v1"
            or set(files) != {*expected, manifest_path}
            or any(hashlib.sha256(files[name].encode()).hexdigest() != digest for name, digest in expected.items())):
        raise ResearchStopped("public-file-hash-mismatch")
    for value in files.values():
        reject_private_fields(json.loads(value))
    return {name: value.encode("utf-8") for name, value in files.items()}


def runtime_summary(work):
    """Keep numeric server resource evidence; never copy error/build-info text."""
    from pact.e206 import _public_number
    result = {"schema_version": "e206-ci-public-runtime-v1", "models": {name: [] for name in MODELS}}
    counts = {"server_peak_rss_bytes", "logical_cpus_reported", "python_openblas_threads", "python_omp_threads",
              "client_timeout_seconds"}
    numbers = {"server_cpu_seconds", "wall_seconds", "load_seconds", *counts}
    for name in MODELS:
        for path in sorted((work / "private-runtime" / name).glob("*.json")):
            if path.is_symlink():
                raise ResearchStopped("runtime-symlink")
            value = Q.read(path)
            if value.get("name") != name or value.get("phase") != "collect":
                raise ResearchStopped("runtime-identity-mismatch")
            row = {"name": name, "phase": "collect", "checkpoint_only": value.get("checkpoint_only") is True}
            if value.get("status") in {"starting", "running", "completed", "failed", "paused"}:
                row["status"] = value["status"]
            if "error_type" in value:
                row["error_type"] = value["error_type"] if value["error_type"] in ERROR_KINDS else "OtherError"
            for key in numbers:
                number = _public_number(value.get(key), integer=key in counts)
                if number is not None:
                    row[key] = number
            for key in ("deployment_sha256", "native_chat_template_sha256"):
                if type(value.get(key)) is str and HASH.fullmatch(value[key]):
                    row[key] = value[key]
            result["models"][name].append(row)
    return result


def research_archives(repo, session, custody, pin):
    """Validate and encrypt original research caches, without publishing files."""
    prereg_path = session / "E206_local_preregistration.json"
    archives, inventories = [], {}
    if prereg_path.exists():
        from pact import e206 as E, rare_verifier as RV
        from pact.estimators import llm as L
        from pact.local_backend import LocalBackend, digest
        prereg, ctx = E.bound_context(prereg_path)
        for name in MODELS:
            model_root = session / "exploration" / name
            if not model_root.exists():
                continue
            backend = LocalBackend(name, prereg["deployments"][name], "http://127.0.0.1:1/v1", model_root / "cache")
            keys = [backend.cache_path(L.RISK_SYSTEM, L._traj(item), L._risk_schema(), "risk").stem for item in ctx["items"]]
            keys += [backend.cache_path(RV.SYSTEM, RV.user_prompt(ctx["items"][i], ctx["targets"]), RV.schema(ctx["targets"]),
                                        f"verify-pred/{RV.PROMPT_VERSION}").stem for i in ctx["candidates"]]
            provenance = {"experiment": "E206", "preregistration_sha256": Q.sha(prereg_path),
                          "execution_source_binding_sha256": Q.sha(session / "execution-source-binding.json"),
                          "deployment_sha256": digest(prereg["deployments"][name]),
                          "run_id": session.name}
            snapshot = custody.package_model_cache(model_root, model=name, expected_cache_keys=keys,
                provenance=provenance, complete=(model_root / "complete.json").is_file())
            archive = custody.encrypt_snapshot(snapshot, repo / CERTIFICATE, expected_cert_sha256=pin)
            archives.append(archive)
            inventories[name] = {p.name: Q.sha(p) for p in sorted((model_root / "cache").glob("*.json"))}
    return archives, inventories


def qualification_log_bundle(work):
    """Retain original fictional qualification outputs on success or failure.

    The qualifier can fail before evidence is copied into the research session.
    Its original work area is therefore the source. Q's explicit allowlist keeps
    all research directories out; its original file bytes and hashes survive.
    Temporary packing leaves no write-once state behind if later checks fail.
    """
    evidence = work / "qualification/evidence"
    if not evidence.exists():
        return None
    paths = [p for p in sorted(evidence.rglob("*")) if p.is_file() and Q.allowed_evidence(p.relative_to(evidence))]
    if any(p.is_symlink() for p in paths):
        raise ResearchStopped("qualification-evidence-symlink")
    if len(paths) > 500 or sum(p.stat().st_size for p in paths) > Q.MAX_ARTIFACT_BYTES - 100_000:
        raise ResearchStopped("qualification-evidence-size-limit")
    with tempfile.TemporaryDirectory(prefix="e206-public-staging-", dir=work) as directory:
        staging = Path(directory)
        for source in paths:
            target = staging / "evidence" / source.relative_to(evidence)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        with contextlib.redirect_stdout(io.StringIO()):
            artifact = Q.pack(staging)
        return Q.encode_log_bundle(artifact)


def validate_combined_public_sizes(numeric_bundle, qualification_bundle):
    totals = {"compressed_bytes": 0, "uncompressed_bytes": 0}
    for prefix, bundle in ((PREFIX, numeric_bundle), (Q.LOG_PREFIX, qualification_bundle)):
        if bundle is None:
            continue
        header = bundle.splitlines()[0]
        marker = prefix + " BEGIN "
        if not header.startswith(marker):
            raise ResearchStopped("invalid-staged-public-bundle")
        metadata = json.loads(header[len(marker):])
        for key in totals:
            if type(metadata.get(key)) is not int or metadata[key] < 0:
                raise ResearchStopped("invalid-staged-public-size")
            totals[key] += metadata[key]
    if totals["compressed_bytes"] > MAX_PUBLIC_COMPRESSED or totals["uncompressed_bytes"] > MAX_PUBLIC_BYTES:
        raise ResearchStopped("combined-public-size-limit")
    return totals


def export(repo, work, session):
    """Validate every payload before retaining export state or printing chunks."""
    custody = importlib.import_module("e206_private_custody")
    contract = Q.read(repo / CONTRACT)
    pin = contract["recipient_certificate_sha256"]
    custody.certificate_info(repo / CERTIFICATE, expected_cert_sha256=pin)
    if repository_sources(repo) != Q.read(session / "execution-source-binding.json")["files"]:
        raise ResearchStopped("execution-source-changed")
    archives, inventories = research_archives(repo, session, custody, pin)
    if sum(len(archive.ciphertext) for archive in archives) > MAX_PRIVATE_TOTAL:
        raise ResearchStopped("private-total-size-limit")
    encoded, receipts = [], {}
    for archive in archives:
        buffer = io.StringIO()
        receipts[archive.model] = custody.emit_log_chunks(archive, stream=buffer)
        encoded.append(buffer.getvalue())
    metadata = {"custody-receipts.json": receipts, "cache-inventory.json": inventories,
                "runtime-summary.json": runtime_summary(work)}
    pending = {session / name: (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
               for name, value in metadata.items()}
    bundle = public_bundle(repo, session, pending)
    qualification = qualification_log_bundle(work)
    validate_combined_public_sizes(bundle, qualification)
    # A validation failure above leaves no sealed files or final receipts, so a
    # corrected export can be retried without replacing an earlier artifact.
    sealed = work / "sealed"
    targets = [sealed / (archive.model + ".cms") for archive in archives] + list(pending)
    if any(path.exists() for path in targets):
        raise ResearchStopped("export-artifacts-already-present")
    sealed.mkdir(exist_ok=True)
    for archive in archives:
        with (sealed / (archive.model + ".cms")).open("xb") as stream:
            stream.write(archive.ciphertext)
    for path, data in pending.items():
        with path.open("xb") as stream:
            stream.write(data)
    for value in encoded:
        print(value, end="", flush=True)
    if qualification is not None:
        print(qualification, end="", flush=True)
    print(bundle, end="", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--execute", action="store_true")
    action.add_argument("--export", action="store_true")
    args = parser.parse_args(argv)
    repo, work = args.repo.resolve(), args.work.resolve()
    if not RUN.fullmatch(args.run_id) or repo == work or repo in work.parents:
        parser.error("a numeric run-attempt ID and a separate runner-temporary work directory are required")
    sys.path.insert(0, str(repo / "src"))
    phases = Phases(repo, work, args.run_id)
    if args.export:
        try:
            export(repo, work, phases.session)
            return 0
        except BaseException as error:
            print(json.dumps({"export": "failed", "failure_kind": error_kind(error)}), flush=True)
            return 1
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    try:
        phases.validate()
        run_pipeline(phases)
    except BaseException as error:
        phases.status["failure_kind"] = error_kind(error)
    finally:
        if phases.session.is_dir():
            Q.write_new(phases.session / "research-status.json", phases.status)
        print(json.dumps(phases.status, sort_keys=True), flush=True)
    return 0 if phases.status["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
