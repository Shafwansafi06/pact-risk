"""Prospective CI gates using fake phases only; no research cache or model calls."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("e205_research_ci_test", ROOT / ".github/scripts/e205_research.py")
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)
CANARY = "PRIVATE_CI_ERROR_AND_TRAJECTORY_CANARY"


class FakePhases:
    def __init__(self, failed=None):
        self.failed, self.events = failed, []

    def mark(self, name):
        self.events.append(name)

    def qualify(self):
        return self.failed != "qualify"

    def prepare(self):
        if self.failed == "prepare":
            raise R.ResearchStopped("synthetic-freeze-refused")

    def collect(self, name):
        return self.failed != "collect-" + name

    def evaluate(self):
        assert self.events[:4] == ["qualify", "prepare", "collect-qwen", "collect-ministral"]

    def select(self):
        assert self.events[-2:] == ["evaluate", "select"]

    def replay(self):
        assert self.events[-2:] == ["select", "replay"]


def test_scientific_sequence_qualifies_both_then_freezes_before_collection():
    phases = FakePhases()
    R.run_pipeline(phases)
    assert phases.events == ["qualify", "prepare", "collect-qwen", "collect-ministral",
                             "evaluate", "select", "replay", "complete"]


@pytest.mark.parametrize("failure", ["qualify", "prepare", "collect-qwen", "collect-ministral"])
def test_missing_gate_or_partial_model_never_scores_selects_or_replays(failure):
    phases = FakePhases(failure)
    with pytest.raises(R.ResearchStopped):
        R.run_pipeline(phases)
    assert phases.events[-1] == failure
    assert not set(phases.events) & {"evaluate", "select", "replay", "complete"}
    if failure in {"qualify", "prepare"}:
        assert not any(event.startswith("collect-") for event in phases.events)


def test_missing_custody_fails_before_workdir_or_model_execution(tmp_path, monkeypatch):
    repo, work = tmp_path / "repo", tmp_path / "work"
    repo.mkdir()
    phases = R.Phases(repo, work, "100-1")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RUNNER_OS", "Linux")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/ci/e205-research")
    monkeypatch.setattr(R.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(R.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(R.Q, "output", lambda *_: "")
    monkeypatch.setattr(R.subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(returncode=0))
    original_read = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path, *args, **kwargs:
                        'ID=ubuntu\nVERSION_ID="24.04"\n' if str(path) == "/etc/os-release"
                        else original_read(path, *args, **kwargs))
    monkeypatch.setattr(R.importlib, "import_module", lambda _: SimpleNamespace(
        certificate_info=lambda *_args, **_kwargs: pytest.fail("missing contract reached certificate/model use")))
    with pytest.raises(FileNotFoundError):
        phases.validate()
    assert not work.exists() and not phases.session.exists()


def test_child_failures_stay_in_private_logs_and_deadline_prevents_new_child(tmp_path, monkeypatch, capsys):
    calls = []

    class Process:
        def __init__(self, _command, **kwargs):
            calls.append(True)
            kwargs["stdout"].write(CANARY.encode())

        def wait(self, **_kwargs):
            return 1

    monkeypatch.setattr(R.subprocess, "Popen", Process)
    monkeypatch.setattr(R.Q, "stop", lambda _: None)
    monkeypatch.setattr(R.time, "monotonic", lambda: 100.0)
    path = tmp_path / "private.log"
    with pytest.raises(R.ResearchStopped) as error:
        R.child(["synthetic-command"], repo=tmp_path, private_log=path, deadline=1000)
    assert CANARY not in str(error.value) + capsys.readouterr().out
    assert path.read_text() == CANARY
    with pytest.raises(R.ResearchStopped, match="soft-deadline"):
        R.child(["must-not-start"], repo=tmp_path, private_log=tmp_path / "absent.log", deadline=120)
    assert calls == [True] and not (tmp_path / "absent.log").exists()


def test_synthetic_projection_preserves_gate_fields_and_original_report():
    report = {"eligible": True, "valid": 20, "failed": 0, "n_cases": 20, "accuracy_evaluated": False,
              "cases_sha256": "a" * 64,
              "records": [{"example_id": f"E205-SYNTH-{i:02d}", "task": "risk" if i % 2 else "verify",
                           "status": "valid", "input_tokens": 20, "output_tokens": 30, "secs": 1.2,
                           "context": {"prompt_tokens": 20},
                           "extra": {"failed_attempts": [{"attempt": 1, "kind": "ValueError", "error": CANARY}]}}
                          for i in range(1, 21)]}
    original = copy.deepcopy(report)
    projected = R.sanitized_smoke(report)
    assert report == original and CANARY in json.dumps(report)
    assert CANARY not in json.dumps(projected)
    assert {k: v for k, v in projected.items() if k != "records"} == {k: v for k, v in report.items() if k != "records"}
    assert [{k: v for k, v in r.items() if k != "extra"} for r in projected["records"]] == [
        {k: v for k, v in r.items() if k != "extra"} for r in report["records"]]


@pytest.fixture
def public_session(tmp_path):
    session = tmp_path / "runs/e205/ci-research/100-1"
    session.mkdir(parents=True)
    (session / "research-status.json").write_text(json.dumps({"completed": False, "failure_kind": "TimeoutError"}))
    (session / "execution-source-binding.json").write_text(json.dumps({"files": {"source.py": "a" * 64}}))
    return tmp_path, session


def test_public_allowlist_excludes_private_directories_and_roundtrips_exact_bytes(public_session):
    repo, session = public_session
    private = session / "exploration/qwen/cache/DO_NOT_PUBLISH.txt"
    private.parent.mkdir(parents=True)
    private.write_text(CANARY)
    (session / "private-runtime.log").write_text(CANARY)
    encoded = R.public_bundle(repo, session)
    recovered = R.decode_public_bundle("timestamp " + encoded.replace("\n", "\ntimestamp ").rstrip("timestamp "))
    assert CANARY not in b"".join(recovered.values()).decode()
    assert not any("cache/" in path or path.endswith(".log") for path in recovered)
    for path, content in recovered.items():
        if not path.endswith("public-artifact-manifest.json"):
            assert content == (repo / path).read_bytes()


def test_public_allowed_path_still_rejects_raw_text_or_freeform_error(public_session):
    repo, session = public_session
    report = session / "exploration/report.json"
    report.parent.mkdir()
    report.write_text(json.dumps({"inference_records": {"qwen": [{"extra": {"failed_attempts": [{"error": CANARY}]}}]}}))
    with pytest.raises(R.ResearchStopped, match="private-text"):
        R.public_bundle(repo, session)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "corrupt"])
def test_public_decoder_rejects_truncated_repeated_or_modified_chunks(public_session, mutation):
    repo, session = public_session
    lines = R.public_bundle(repo, session).splitlines()
    chunk = next(i for i, line in enumerate(lines) if " CHUNK " in line)
    if mutation == "missing":
        lines.pop(chunk)
    elif mutation == "duplicate":
        lines.insert(chunk, lines[chunk])
    else:
        prefix, data = lines[chunk].rsplit(" ", 1)
        lines[chunk] = prefix + " " + ("A" if data[0] != "A" else "B") + data[1:]
    with pytest.raises((R.ResearchStopped, ValueError)):
        R.decode_public_bundle("\n".join(lines))


@pytest.mark.parametrize("cap", ["MAX_PUBLIC_BYTES", "MAX_PUBLIC_COMPRESSED"])
def test_public_bundle_enforces_both_size_caps(public_session, monkeypatch, cap):
    monkeypatch.setattr(R, cap, 10)
    with pytest.raises(R.ResearchStopped, match="size-limit"):
        R.public_bundle(*public_session)


def test_source_manifest_includes_present_ci_and_public_custody_files_only(tmp_path, monkeypatch):
    from pact import e205 as E
    names = [".github/scripts/e205_research.py", ".github/scripts/e205_private_custody.py",
             ".github/workflows/e205-research.yml", ".github/e205-ci-assets.json",
             ".github/e205-ci-requirements.txt", R.CONTRACT, R.CERTIFICATE]
    for name in [*names, ".github/DO_NOT_INCLUDE_PRIVATE_KEY.key"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic source fixture")
    monkeypatch.setattr(E, "ROOT", tmp_path)
    assert set(E._source_manifest()) == set(names)


def test_workflow_is_dedicated_public_read_only_and_bounded():
    text = (ROOT / ".github/workflows/e205-research.yml").read_text()
    assert "branches: [ci/e205-research]" in text
    assert "github.event.repository.private == false" in text
    assert "runs-on: ubuntu-24.04" in text and "timeout-minutes: 360" in text
    assert "timeout-minutes: 20" in text and "if: ${{ always() }}" in text
    assert "contents: read" in text and "persist-credentials: false" in text
    assert all(forbidden not in text for forbidden in ("secrets.", "actions/cache", "actions/upload-artifact",
                                                       "workflow_dispatch", "contents: write", "pull_request:"))


def test_exception_class_projection_never_uses_the_exception_message():
    assert R.error_kind(RuntimeError(CANARY)) == "RuntimeError"
    custom = type(CANARY, (Exception,), {})
    assert R.error_kind(custom(CANARY)) == "OtherError"


def test_runtime_summary_retains_only_numeric_resources_fixed_statuses_and_hashes(tmp_path):
    runtime = tmp_path / "private-runtime/qwen"
    runtime.mkdir(parents=True)
    record = {"name": "qwen", "phase": "collect", "status": "failed", "error": CANARY,
              "error_type": CANARY, "runtime_build_info": CANARY, "server_peak_rss_bytes": 12345,
              "server_cpu_seconds": 35.5, "wall_seconds": 20.0, "logical_cpus_reported": 4,
              "load_seconds": CANARY, "deployment_sha256": "a" * 64,
              "native_chat_template_sha256": CANARY, "checkpoint_only": True}
    path = runtime / "qwen-collect-synthetic.checkpoint.json"
    path.write_text(json.dumps(record))
    summary = R.runtime_summary(tmp_path)
    assert CANARY not in json.dumps(summary)
    row = summary["models"]["qwen"][0]
    assert row["server_peak_rss_bytes"] == 12345 and row["server_cpu_seconds"] == 35.5
    assert row["status"] == "failed" and row["error_type"] == "OtherError"
    assert row["checkpoint_only"] is True and row["deployment_sha256"] == "a" * 64
    assert CANARY in path.read_text()


def original_qualification_fixture(work, passed):
    """Fictional qualification fixtures only; never AgentRisk research caches."""
    evidence = work / "qualification/evidence"
    evidence.mkdir(parents=True)
    files = {}
    report = {"eligible": passed, "completed": True, "synthetic_test": True,
              "failure": None if passed else {"kind": "RuntimeError", "message": "Fictional context-audit failure"}}
    path = evidence / "qualification.json"
    path.write_text(json.dumps(report))
    files["qualification.json"] = path.read_bytes()
    for name in R.MODELS:
        for case in range(1, 21):
            relative = f"synthetic/{name}/cache/{case:064x}.json"
            path = evidence / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = (json.dumps({"kind": "original fictional synthetic fixture", "case": f"E205-SYNTH-{case:02d}",
                               "rationale": "Original fictional timer fixture é."}, ensure_ascii=False, indent=2)
                   .replace("\n", "\r\n") + "\r\n").encode()
            path.write_bytes(raw)
            files[relative] = raw
    # A research-like directory is deliberately outside Q's synthetic allowlist.
    excluded = evidence / "exploration/qwen/DO_NOT_PUBLISH.txt"
    excluded.parent.mkdir(parents=True)
    excluded.write_text(CANARY)
    return files


@pytest.mark.parametrize("passed", [False, True])
def test_original_qualification_retains_all_40_fictional_cache_bytes_including_failed_gate(tmp_path, passed):
    work = tmp_path / "work"
    original = original_qualification_fixture(work, passed)
    log = R.qualification_log_bundle(work)
    recovered = R.Q.decode_log_bundle(log)
    assert sum("/cache/" in name for name in recovered) == 40
    assert all(recovered[name] == raw for name, raw in original.items())
    assert json.loads(recovered["qualification.json"])["eligible"] is passed
    assert CANARY not in b"".join(recovered.values()).decode()
    assert not (work / "qualification/artifact").exists()


@pytest.fixture
def staged_export(public_session, tmp_path, monkeypatch):
    repo, session = public_session
    work = tmp_path / "private-work"
    original = original_qualification_fixture(work, passed=False)
    contract = repo / R.CONTRACT
    contract.parent.mkdir(parents=True, exist_ok=True)
    contract.write_text(json.dumps({"recipient_certificate_sha256": "c" * 64}))
    (session / "execution-source-binding.json").write_text(json.dumps({"files": {}}))
    monkeypatch.setattr(R, "repository_sources", lambda _: {})
    # Fake custody phase only: real CMS validation/encryption is covered by the
    # custody module's OpenSSL tests. No fake research response files are made.
    archive = SimpleNamespace(model="qwen", ciphertext=b"SYNTHETIC_OPAQUE_ARCHIVE_FIXTURE")
    def emit(archive, stream):
        stream.write("SYNTHETIC_CUSTODY_PHASE\n")
        return {"model": archive.model, "ciphertext_sha256": hashlib.sha256(archive.ciphertext).hexdigest(),
                "ciphertext_bytes": len(archive.ciphertext)}
    custody = SimpleNamespace(certificate_info=lambda *_args, **_kwargs: {}, emit_log_chunks=emit)
    monkeypatch.setattr(R.importlib, "import_module", lambda _: custody)
    monkeypatch.setattr(R, "research_archives", lambda *_: ([archive], {"qwen": {}}))
    return SimpleNamespace(repo=repo, session=session, work=work, original=original, archive=archive)


def test_failed_qualification_child_still_exports_original_evidence(staged_export, monkeypatch, capsys):
    fixture = staged_export
    phases = R.Phases(fixture.repo, fixture.work, fixture.session.name)
    def fail(*_args):
        raise R.ResearchStopped("private-child-failed")
    monkeypatch.setattr(phases, "command", fail)
    with pytest.raises(R.ResearchStopped):
        phases.qualify()
    assert not phases.qualification.exists()
    R.export(fixture.repo, fixture.work, fixture.session)
    recovered = R.Q.decode_log_bundle(capsys.readouterr().out)
    assert all(recovered[name] == raw for name, raw in fixture.original.items())
    assert json.loads(recovered["qualification.json"])["eligible"] is False


@pytest.mark.parametrize("validation", ["public_bundle", "validate_combined_public_sizes"])
def test_export_validation_failure_leaves_no_final_state_and_retry_succeeds(staged_export, monkeypatch, capsys, validation):
    fixture = staged_export
    real = getattr(R, validation)
    attempts = []
    def fail_once(*args, **kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise R.ResearchStopped("synthetic-validation-failure")
        return real(*args, **kwargs)
    monkeypatch.setattr(R, validation, fail_once)
    with pytest.raises(R.ResearchStopped, match="validation-failure"):
        R.export(fixture.repo, fixture.work, fixture.session)
    assert capsys.readouterr().out == ""
    assert not (fixture.work / "sealed").exists()
    for name in ("custody-receipts.json", "cache-inventory.json", "runtime-summary.json"):
        assert not (fixture.session / name).exists()
    R.export(fixture.repo, fixture.work, fixture.session)
    published = capsys.readouterr().out
    assert (fixture.work / "sealed/qwen.cms").read_bytes() == fixture.archive.ciphertext
    assert R.Q.decode_log_bundle(published)["qualification.json"] == fixture.original["qualification.json"]
    recovered = R.decode_public_bundle(published)
    assert CANARY not in b"".join(recovered.values()).decode()
    for name, raw in recovered.items():
        if not name.endswith("public-artifact-manifest.json"):
            assert (fixture.repo / name).read_bytes() == raw


def test_combined_public_cap_counts_both_individually_valid_bundles(public_session, tmp_path, monkeypatch):
    numeric = R.public_bundle(*public_session)
    work = tmp_path / "qualification-work"
    original_qualification_fixture(work, passed=True)
    qualification = R.qualification_log_bundle(work)
    totals = R.validate_combined_public_sizes(numeric, qualification)
    monkeypatch.setattr(R, "MAX_PUBLIC_COMPRESSED", totals["compressed_bytes"] - 1)
    with pytest.raises(R.ResearchStopped, match="combined-public-size-limit"):
        R.validate_combined_public_sizes(numeric, qualification)
