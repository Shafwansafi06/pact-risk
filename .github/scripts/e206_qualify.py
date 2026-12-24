"""Optional Actions qualification only: original synthetic generation + token audits.

This helper has no exploration, evaluation, selection, confirmation or hosted-provider
command. Evidence is emitted as bounded log chunks; no Actions artifact is uploaded.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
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
import tarfile
import time


MAX_ARTIFACT_BYTES = 10 * 1024 * 1024
MAX_LOG_BUNDLE_BYTES = 1024 * 1024
LOG_CHUNK_CHARS = 3072
LOG_PREFIX = "E206_LOG_BUNDLE_V1"
MODELS = ("qwen", "ministral")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def output(command, repo):
    return subprocess.check_output(command, cwd=repo, text=True, timeout=60).strip()


def download(asset, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        pending = target.with_suffix(target.suffix + ".part")
        subprocess.run([
            "curl", "--fail", "--location", "--silent", "--show-error",
            "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "20",
            "--max-time", "900", "--retry", "2", "--retry-all-errors",
            "--output", str(pending), asset["url"],
        ], check=True, timeout=2850)
        if sha(pending) != asset["sha256"] or (
                "bytes" in asset and pending.stat().st_size != asset["bytes"]):
            raise ValueError(f"download content mismatch: {target.name}")
        pending.rename(target)
    if sha(target) != asset["sha256"] or (
            "bytes" in asset and target.stat().st_size != asset["bytes"]):
        raise ValueError(f"download content mismatch: {target.name}")
    return {"url": asset["url"], "sha256": sha(target), "bytes": target.stat().st_size}


def stop(process):
    if process.poll() is None:
        # The wrapper catches KeyboardInterrupt and closes its separate server/client
        # process groups in finally, preserving truthful incomplete-run evidence.
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def declaration(repo, name, spec, environment_sha):
    template = repo / "configs/e206/deployments" / f"{name}.json"
    value = read(template)
    asset = spec["models"][name]
    expected = {"file_sha256": asset["sha256"], "revision": asset["revision"],
                "model_file": asset["filename"], "model_bytes": asset["bytes"],
                "runtime_binary_sha256": spec["runtime"]["binary_sha256"],
                "runtime_archive_sha256": spec["runtime"]["sha256"],
                "runtime_source_commit": spec["runtime"]["source_commit"]}
    if any(value.get(key) != wanted for key, wanted in expected.items()):
        raise ValueError(f"{name}: repository deployment does not match pinned assets")
    flags = list(value["server_arguments"])
    for key in ("--threads", "--threads-batch"):
        flags[flags.index(key) + 1] = str(spec["threads"])
    for key, wanted in {"--device": "none", "--parallel": "1", "--host": "127.0.0.1", "--port": "18081",
                        "--ctx-size": str(value["context_length"])}.items():
        if key not in flags or flags[flags.index(key) + 1] != wanted:
            raise ValueError(f"{name}: incompatible CPU qualification setting {key}")
    # Do not silently carry an unverified polling change from a later template.
    for key in ("--poll", "--poll-batch"):
        if key in flags:
            index = flags.index(key)
            del flags[index:index + 2]
    if spec["poll_zero"]:
        raise ValueError("poll-zero activation requires a reviewed helper/wrapper update after the probe")
    value["server_arguments"] = flags
    value["ci_qualification"] = {
        "kind": "fresh deployment qualification on a standard public Ubuntu Actions runner",
        "environment_sha256": environment_sha, "template_sha256": sha(template),
        "threads": spec["threads"], "poll_zero": False,
        "selection": "hardware feasibility and schema reliability only; no research scores",
        "transport_and_sampling": "unchanged from the repository template; new four-thread execution",
    }
    return value


def allowed_evidence(relative):
    parts = relative.parts
    if len(parts) == 1:
        return relative.name in {"environment.json", "assets.json", "sources.json",
                                 "downloads.json", "qualification.json"}
    if parts[0] == "deployments":
        return len(parts) == 2 and relative.name in {
            "qwen.json", "ministral.json", "qwen-context.json", "ministral-context.json"}
    if parts[0] == "runtime":
        return len(parts) == 2 and relative.suffix == ".json"
    if parts[0] == "synthetic" and len(parts) >= 3 and parts[1] in MODELS:
        if len(parts) == 3:
            return relative.name in {"manifest.json", "report.json", "failures.jsonl"}
        return (parts[2] == "cache" and relative.suffix == ".json" and
                (len(parts) == 4 or (len(parts) == 5 and parts[3] == ".attempts")))
    return False


def pack(work):
    evidence, artifact = work / "evidence", work / "artifact"
    if artifact.exists():
        raise ValueError("refusing to replace a prior artifact directory")
    files = [p for p in sorted(evidence.rglob("*")) if p.is_file() and
             allowed_evidence(p.relative_to(evidence))] if evidence.exists() else []
    if any(p.is_symlink() for p in files):
        raise ValueError("evidence symlinks are not allowed")
    size = sum(p.stat().st_size for p in files)
    if size > MAX_ARTIFACT_BYTES - 100_000 or len(files) > 500:
        raise ValueError("evidence exceeds the bounded 10 MiB artifact budget")
    manifest = {"schema_version": "e206-ci-artifact-v1", "raw_data_included": False,
                "weights_included": False, "scope": "synthetic qualification and metadata only",
                "payload_bytes": size, "max_artifact_bytes": MAX_ARTIFACT_BYTES,
                "qualification_present": (evidence / "qualification.json").is_file(),
                "files": {p.relative_to(evidence).as_posix(): sha(p) for p in files}}
    artifact.mkdir(parents=True)
    for source in files:
        target = artifact / source.relative_to(evidence)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    write_new(artifact / "artifact-manifest.json", manifest)
    print(json.dumps({"artifact": str(artifact), "payload_bytes": size, "files": len(files)}), flush=True)
    return artifact


def encode_log_bundle(artifact):
    """Serialize byte-exact UTF-8 evidence with fixed gzip metadata and bounded size."""
    files = {p.relative_to(artifact).as_posix(): p.read_bytes().decode("utf-8")
             for p in sorted(artifact.rglob("*")) if p.is_file()}
    raw = json.dumps({"schema_version": "e206-ci-log-bundle-v1", "files": files},
                     sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_ARTIFACT_BYTES:
        raise ValueError("uncompressed log bundle exceeds 10 MiB")
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, compresslevel=9, mtime=0) as compressor:
        compressor.write(raw)
    compressed = buffer.getvalue()
    if len(compressed) > MAX_LOG_BUNDLE_BYTES:
        raise ValueError("compressed log bundle exceeds 1 MiB")
    encoded = base64.b64encode(compressed).decode("ascii")
    chunks = [encoded[i:i + LOG_CHUNK_CHARS] for i in range(0, len(encoded), LOG_CHUNK_CHARS)]
    metadata = {"schema_version": "e206-ci-log-bundle-v1", "encoding": "gzip+base64",
                "sha256": hashlib.sha256(compressed).hexdigest(),
                "uncompressed_sha256": hashlib.sha256(raw).hexdigest(),
                "compressed_bytes": len(compressed), "uncompressed_bytes": len(raw),
                "chunks": len(chunks), "chunk_chars": LOG_CHUNK_CHARS, "files": len(files)}
    lines = [LOG_PREFIX + " BEGIN " + json.dumps(metadata, sort_keys=True, separators=(",", ":"))]
    lines.extend(f"{LOG_PREFIX} CHUNK {i:04d}/{len(chunks):04d} {chunk}"
                 for i, chunk in enumerate(chunks, 1))
    lines.append(LOG_PREFIX + " END " + metadata["sha256"])
    return "\n".join(lines) + "\n"


def decode_log_bundle(log_text):
    """Recover and verify allowlisted files from complete, possibly timestamped logs.

    Returns {relative POSIX path: original bytes}; it does not write any files.
    Missing, repeated, reordered, truncated or corrupted chunks are rejected.
    """
    starts, ends, chunks = [], [], []
    for line in log_text.splitlines():
        begin = re.search(r"\b" + LOG_PREFIX + r" BEGIN (\{.*\})$", line)
        chunk = re.search(r"\b" + LOG_PREFIX + r" CHUNK (\d{4})/(\d{4}) ([A-Za-z0-9+/=]+)$", line)
        end = re.search(r"\b" + LOG_PREFIX + r" END ([0-9a-f]{64})$", line)
        if begin:
            starts.append(json.loads(begin.group(1)))
        if chunk:
            chunks.append((int(chunk.group(1)), int(chunk.group(2)), chunk.group(3)))
        if end:
            ends.append(end.group(1))
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError("expected exactly one complete evidence log bundle")
    meta = starts[0]
    if (meta.get("schema_version") != "e206-ci-log-bundle-v1" or meta.get("encoding") != "gzip+base64"
            or meta.get("chunk_chars") != LOG_CHUNK_CHARS):
        raise ValueError("unsupported evidence log encoding")
    bounds = {"compressed_bytes": MAX_LOG_BUNDLE_BYTES, "uncompressed_bytes": MAX_ARTIFACT_BYTES,
              "chunks": 500, "files": 501}
    if any(type(meta.get(k)) is not int or not 1 <= meta[k] <= cap for k, cap in bounds.items()):
        raise ValueError("evidence log bundle exceeds a size or count limit")
    if (len(chunks) != meta["chunks"] or [i for i, _, _ in chunks] != list(range(1, len(chunks) + 1))
            or any(n != meta["chunks"] or not 1 <= len(data) <= LOG_CHUNK_CHARS for _, n, data in chunks)
            or any(len(data) != LOG_CHUNK_CHARS for _, _, data in chunks[:-1])):
        raise ValueError("evidence chunks are missing, repeated, reordered or truncated")
    compressed = base64.b64decode("".join(data for _, _, data in chunks), validate=True)
    if (len(compressed) != meta["compressed_bytes"] or hashlib.sha256(compressed).hexdigest() != meta.get("sha256")
            or ends[0] != meta["sha256"]):
        raise ValueError("compressed evidence checksum differs")
    with gzip.GzipFile(fileobj=io.BytesIO(compressed), mode="rb") as decoder:
        raw = decoder.read(MAX_ARTIFACT_BYTES + 1)
    if (len(raw) != meta["uncompressed_bytes"] or len(raw) > MAX_ARTIFACT_BYTES
            or hashlib.sha256(raw).hexdigest() != meta.get("uncompressed_sha256")):
        raise ValueError("uncompressed evidence checksum or size differs")
    payload = json.loads(raw.decode("utf-8"))
    contents = payload.get("files")
    if payload.get("schema_version") != "e206-ci-log-bundle-v1" or not isinstance(contents, dict) or len(contents) != meta["files"]:
        raise ValueError("invalid evidence file manifest")
    files = {}
    for name, value in contents.items():
        path = PurePosixPath(name)
        if (not isinstance(value, str) or path.is_absolute() or ".." in path.parts or "\\" in name
                or path.as_posix() != name or
                (name != "artifact-manifest.json" and not allowed_evidence(path))):
            raise ValueError("evidence contains a file outside the allowlist")
        files[name] = value.encode("utf-8")
    manifest = json.loads(files["artifact-manifest.json"].decode("utf-8"))
    expected = manifest.get("files", {})
    if (manifest.get("schema_version") != "e206-ci-artifact-v1" or
            set(files) != {*expected, "artifact-manifest.json"} or
            any(hashlib.sha256(files[name]).hexdigest() != digest for name, digest in expected.items()) or
            sum(len(files[name]) for name in expected) != manifest.get("payload_bytes")):
        raise ValueError("individual evidence file checksums or coverage differ")
    return files


def execute(repo, work):
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("RUNNER_OS") != "Linux":
        raise ValueError("execution is restricted to the explicitly adopted Linux Actions workflow")
    if platform.machine() != "x86_64" or sys.version_info[:2] != (3, 12):
        raise ValueError("qualification expects x86_64 and Python 3.12")
    if work.exists():
        raise ValueError("qualification requires a fresh work directory for this run attempt")
    evidence = work / "evidence"
    evidence.mkdir(parents=True)
    spec_path = repo / ".github/e206-ci-assets.json"
    spec = read(spec_path)
    if spec["threads"] != 4 or set(spec["models"]) != set(MODELS):
        raise ValueError("unreviewed qualification resources or model set")
    environment = {
        "schema_version": "e206-ci-environment-v1", "scope": "synthetic + token audit only",
        "platform": platform.platform(), "python": sys.version, "logical_cpus": os.cpu_count(),
        "cpu_information": output(["lscpu", "--json"], repo),
        "memory_information": Path("/proc/meminfo").read_text(),
        "os_release": Path("/etc/os-release").read_text(),
        "github": {k: os.environ.get(k) for k in (
            "GITHUB_REPOSITORY", "GITHUB_SHA", "GITHUB_REF", "GITHUB_RUN_ID",
            "GITHUB_RUN_ATTEMPT", "RUNNER_OS", "RUNNER_ARCH", "ImageOS", "ImageVersion")},
        "git_commit": output(["git", "rev-parse", "HEAD"], repo),
        "git_tracked_diff": output(["git", "diff", "--name-only", "HEAD"], repo),
        "pip_freeze": output([sys.executable, "-m", "pip", "freeze", "--all"], repo).splitlines(),
        "worker_threads": 4, "python_blas_threads": 1, "omp_wait_policy": "unset", "gpu": False,
    }
    if environment["git_tracked_diff"]:
        raise ValueError("tracked source changed after checkout")
    write_new(evidence / "environment.json", environment)
    write_new(evidence / "assets.json", spec)
    sources = [*sorted((repo / "src/pact").rglob("*.py")), *sorted((repo / "scripts").glob("*.py")),
               *sorted((repo / "configs/e206/deployments").glob("*.json")),
               *sorted((repo / "policies").glob("*.json")),
               *sorted((repo / "runs/llm_cache").glob("*.json")),
               repo / "registry/frozen/stageC_baselines.json",
               repo / ".github/scripts/e206_qualify.py", repo / ".github/workflows/e206-qualification.yml",
               spec_path, repo / ".github/e206-ci-requirements.txt"]
    source_hashes = {p.relative_to(repo).as_posix(): sha(p) for p in sources}
    write_new(evidence / "sources.json", source_hashes)
    frozen_ids = read(repo / "registry/frozen/stageC_baselines.json")["item_ids"]
    receipts, outcomes = {}, {}
    completed, failure = False, None
    started = time.monotonic()
    try:
        archive = work / "downloads" / spec["runtime"]["filename"]
        receipts["runtime"] = download(spec["runtime"], archive)
        runtime = work / "runtime"
        runtime.mkdir()
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(runtime, filter="data")
        servers = list(runtime.rglob("llama-server"))
        if len(servers) != 1 or sha(servers[0]) != spec["runtime"]["binary_sha256"]:
            raise ValueError("extracted runtime executable differs from the pinned binary")
        # Only train and split membership are needed for the frozen 150/99 token
        # audit. No development labels or dataset text enter the evidence artifact.
        for name, asset in spec["context_data"].items():
            receipts[name] = download(asset, repo / "data/raw" / name)
        for name in MODELS:
            asset = spec["models"][name]
            model_file = work / "models" / asset["filename"]
            receipts[name] = download(asset, model_file)
            deployment = evidence / "deployments" / f"{name}.json"
            write_new(deployment, declaration(repo, name, spec, sha(evidence / "environment.json")))
            command = [sys.executable, "-u", str(repo / "scripts/e206_local_run.py"),
                       "--phase", "smoke", "--name", name, "--model-file", str(model_file),
                       "--server", str(servers[0]), "--deployment", str(deployment),
                       "--synthetic-dir", str(evidence / "synthetic"),
                       "--context-dir", str(evidence / "deployments"),
                       "--runtime-dir", str(evidence / "runtime"), "--timeout-seconds", "4200"]
            env = dict(os.environ, PYTHONPATH=str(repo / "src"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            env.pop("OMP_WAIT_POLICY", None)
            process = subprocess.Popen(command, cwd=repo, env=env, start_new_session=True)
            try:
                returncode = process.wait(timeout=5400)
            except subprocess.TimeoutExpired:
                returncode = 124
            finally:
                stop(process)
            report_path = evidence / "synthetic" / name / "report.json"
            context_path = evidence / "deployments" / f"{name}-context.json"
            report = read(report_path) if report_path.exists() else {}
            context = read(context_path) if context_path.exists() else {}
            context_records = context.get("records", [])
            context_verify = sum("verify" in row for row in context_records)
            context_risk = sum("risk" in row for row in context_records)
            passed = (returncode == 0 and report.get("eligible") is True and report.get("valid") == 20
                      and report.get("failed") == 0 and context.get("passed") is True
                      and context.get("n_items") == 150 and report.get("deployment") == read(deployment)
                      and context.get("deployment") == read(deployment)
                      and context.get("item_ids") == frozen_ids
                      and [row.get("example_id") for row in context_records] == frozen_ids
                      and context_risk == 150 and context_verify == 99
                      and source_hashes == {p.relative_to(repo).as_posix(): sha(p) for p in sources})
            outcomes[name] = {"passed": passed, "returncode": returncode,
                              "deployment_sha256": sha(deployment), "synthetic_cases": report.get("valid", 0),
                              "context_items": context.get("n_items", 0),
                              "context_verifier_prompts": context_verify, "research_generation": False}
            model_file.unlink()  # next model is downloaded/loaded only after this process ends
        completed = True
    except BaseException as error:
        failure = {"kind": type(error).__name__, "message": str(error)[:500]}
        raise
    finally:
        write_new(evidence / "downloads.json", receipts)
        write_new(evidence / "qualification.json", {
            "scope": "deployment qualification only; no AgentRisk generation or scoring",
            "models": outcomes, "completed": completed, "failure": failure,
            "eligible": completed and len(outcomes) == 2 and all(v["passed"] for v in outcomes.values()),
            "api_expenditure_usd": 0, "wall_seconds": time.monotonic() - started,
            "not_preregistration": True, "confirmation": "not run; independent lockbox remains unavailable",
        })
    return 0 if len(outcomes) == 2 and all(v["passed"] for v in outcomes.values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--execute", action="store_true")
    action.add_argument("--pack-only", action="store_true")
    action.add_argument("--emit-log-bundle", action="store_true")
    args = parser.parse_args()
    repo, work = args.repo.resolve(), args.work.resolve()
    if repo == work or repo in work.parents:
        parser.error("use a separate runner-temporary work directory, outside the checkout")
    if args.pack_only or args.emit_log_bundle:
        artifact = pack(work)
        if args.emit_log_bundle:
            print(encode_log_bundle(artifact), end="", flush=True)
        return 0
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"qualification interrupted by signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    return execute(repo, work)


if __name__ == "__main__":
    raise SystemExit(main())
