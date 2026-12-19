"""Public metadata canaries; synthetic responses only and no model/network calls."""
import copy
import json
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

from pact import e205 as E
from pact import e205_evaluation as evaluation
from pact.backends import Result
from pact.data import Example
from pact.e205_protocol import ProtocolError, sha256_file


CANARY = "PRIVATE_TRAJECTORY_SECRET_do_not_publish_e205"


def private_result(output=None):
    return Result(
        output=output or {"rationale": CANARY}, model="synthetic-model", backend="synthetic",
        input_tokens=409, output_tokens=336, secs=12.5, cached=True,
        extra={
            "finish_reason": "stop", "transport": "llama.cpp-native", "attempts": 2,
            "rendered_prompt_sha256": "a" * 64, "deployment_sha256": "b" * 64,
            "failed_attempts": [
                {"attempt": 1, "kind": "TimeoutError", "error": CANARY, "response": CANARY},
                {"attempt": 2, "kind": CANARY, "error": CANARY},
            ],
            "timings": {"prompt_n": 409, "predicted_n": 336, "cache_n": 0,
                        "prompt_ms": 500.0, "predicted_per_second": 7.25,
                        "prompt_text": CANARY, CANARY: 12},
            "authorization": CANARY, "rationale": CANARY, CANARY: {"nested": CANARY},
        },
    )


def test_whitelist_preserves_accounting_but_drops_free_form_text_without_mutation():
    result = private_result()
    original = copy.deepcopy(result.__dict__)
    record = E.public_inference_record("synthetic-public-id", "risk", result)
    assert CANARY not in json.dumps(record)
    assert record["input_tokens"] == 409 and record["output_tokens"] == 336
    assert record["seconds"] == 12.5
    assert record["extra"]["failed_attempts"] == [
        {"attempt": 1, "kind": "TimeoutError"}, {"attempt": 2, "kind": "OtherError"}]
    assert record["extra"]["timings"] == {
        "prompt_n": 409, "predicted_n": 336, "cache_n": 0,
        "prompt_ms": 500.0, "predicted_per_second": 7.25}
    assert record["extra"]["rendered_prompt_sha256"] == "a" * 64
    assert record["extra"]["deployment_sha256"] == "b" * 64
    assert result.__dict__ == original


def test_whitelist_omits_strings_booleans_nonfinite_numbers_and_invalid_hashes():
    result = private_result()
    result.input_tokens, result.output_tokens, result.secs = CANARY, True, float("nan")
    result.extra.update({"finish_reason": CANARY, "transport": CANARY, "attempts": CANARY,
                         "rendered_prompt_sha256": "a" * 64 + CANARY, "deployment_sha256": CANARY,
                         "failed_attempts": [CANARY, {"kind": CANARY, "attempt": True, "error": CANARY}],
                         "timings": {"prompt_n": 1.5, "predicted_n": True, "cache_n": -1,
                                     "prompt_ms": CANARY, "predicted_ms": float("inf"),
                                     "prompt_per_second": -2, "predicted_per_second": 0.0}})
    record = E.public_inference_record("synthetic-public-id", "verify", result)
    assert set(record) == {"example_id", "task", "extra"}
    assert record["extra"] == {"failed_attempts": [{"kind": "OtherError"}],
                               "timings": {"predicted_per_second": 0.0}}
    assert CANARY not in json.dumps(record, allow_nan=False)


@pytest.fixture
def commands(tmp_path, monkeypatch):
    ids = [f"synthetic-public-{i}" for i in range(5)]
    items = [Example(eid, "Original synthetic input", "Original synthetic action", risk_severity=1,
                     risk_domains=["No Material Harm"], risk_drivers=["No Material Risk"],
                     scenario_group=f"synthetic-group-{i}") for i, eid in enumerate(ids)]
    ctx = {"items": items, "candidates": [1, 3], "targets": {}, "frozen": {"item_ids": ids},
           "base_risk": [], "self_verify": {}, "policy": None, "triggers": []}
    prereg = {"deployments": {name: {} for name in E.EXPECTED_MODELS},
              "provenance": {"item_ids": ids, "verification_ids": [ids[1], ids[3]]},
              "inference_budget": {"max_attempts_per_model": 14}}
    prereg_path = tmp_path / "prereg.json"
    prereg_path.write_text(json.dumps(prereg))
    monkeypatch.setattr(E, "bound_context", lambda _: (prereg, ctx))

    class FakeBackend:
        def __init__(self, name, _deployment, _url, cache_dir, **kwargs):
            self.name, self.cache_dir = name, Path(cache_dir)
            self.failure_log = kwargs.get("failure_log")

    monkeypatch.setattr(E, "LocalBackend", FakeBackend)
    risk = private_result({"severity": {"s1": 1.0}, "domains": {"synthetic": .1},
                           "drivers": {"synthetic": .2}, "rationale": CANARY})
    verified = private_result({"severity_band": {"s1_2": 1.0}, "domains": {"synthetic": .1},
                               "drivers": {"synthetic": .2}, "rationale": CANARY})
    monkeypatch.setattr(E, "task_risk", lambda *_: risk)
    monkeypatch.setattr(E, "task_verify", lambda *_: verified)
    monkeypatch.setattr(E, "load_split", lambda *_: items)
    cache_files = []
    for name in E.EXPECTED_MODELS:
        path = tmp_path / "run" / name / "cache" / ("c" * 64 + ".json")
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"private_synthetic_result": risk.__dict__}))
        cache_files.append(path)
    before = {p: p.read_bytes() for p in cache_files}
    args = SimpleNamespace(prereg=prereg_path, run_dir=tmp_path / "run", name="qwen",
                           base_url="http://127.0.0.1:1/v1", call=False,
                           out=tmp_path / "run" / "report.json")
    return SimpleNamespace(args=args, ctx=ctx, ids=ids, risk=risk, verified=verified,
                           before=before, private_files=cache_files)


def test_collect_stdout_and_progress_are_sanitized_and_private_cache_is_unchanged(commands, capsys):
    E.collect(commands.args)
    stdout = capsys.readouterr().out
    progress_path = commands.args.run_dir / "qwen" / "progress.jsonl"
    progress = progress_path.read_text()
    assert CANARY not in stdout + progress
    records = [json.loads(line) for line in progress.splitlines()]
    assert len(records) == 7
    assert [r["example_id"] for r in records[:5]] == commands.ids
    assert {r["task"] for r in records} == {"risk", "verify"}
    assert all(r["cached"] is True and r["extra"]["attempts"] == 2 for r in records)
    assert all(p.read_bytes() == original for p, original in commands.before.items())
    assert all(CANARY in p.read_text() for p in commands.private_files)


def test_evaluation_receipt_binds_sanitized_report_without_changing_scientific_fields(
        commands, monkeypatch, capsys):
    scientific = {"phase": "exploration", "n_items": 5, "item_ids": commands.ids,
                  "predictions": {"symbolic": [0] * 5}, "selected": "symbolic",
                  "configs": {"symbolic": {"macro_f1": .625}}, "selected_refit": None}
    evaluated = []

    def analytical_evaluate(items, base_risk, local, self_verify, frozen, policy, targets, triggers, bootstrap_n):
        assert bootstrap_n == 5000 and items == commands.ctx["items"]
        assert set(local) == E.EXPECTED_MODELS
        for collection in local.values():
            assert collection["risk"] == [commands.risk.output] * 5
            assert collection["verify"] == {i: commands.verified.output for i in (1, 3)}
            assert all(row["rationale"] == CANARY for row in collection["risk"])
        evaluated.append(True)
        return copy.deepcopy(scientific)

    monkeypatch.setattr(evaluation, "evaluate", analytical_evaluate)
    E.evaluate_command(commands.args)
    report_path = commands.args.out
    numeric_path = report_path.with_name("numeric-responses.json")
    receipt_path = report_path.with_name("evaluation-complete.json")
    public = report_path.read_text() + numeric_path.read_text() + receipt_path.read_text() + capsys.readouterr().out
    assert CANARY not in public
    report, receipt = json.loads(report_path.read_text()), json.loads(receipt_path.read_text())
    assert evaluated == [True]
    assert {key: report[key] for key in scientific} == scientific
    assert all(len(rows) == 7 for rows in report["inference_records"].values())
    assert receipt["report_sha256"] == sha256_file(report_path)
    assert receipt["numeric_responses_sha256"] == sha256_file(numeric_path)
    assert receipt["preregistration_sha256"] == sha256_file(commands.args.prereg)
    assert all(p.read_bytes() == original for p, original in commands.before.items())


def test_collection_terminal_failure_does_not_reemit_private_message(commands, monkeypatch, capsys):
    private_failure = commands.args.run_dir / "qwen" / "failures.jsonl"

    def fail(backend, _item):
        assert backend.failure_log == private_failure
        private_failure.write_text(json.dumps({"kind": "RuntimeError", "error": CANARY}) + "\n")
        raise RuntimeError(CANARY)

    monkeypatch.setattr(E, "task_risk", fail)
    with pytest.raises(ProtocolError, match="collection request failed \\(RuntimeError\\)") as caught:
        E.collect(commands.args)
    public_error = "".join(traceback.format_exception(caught.value))
    assert CANARY not in public_error + capsys.readouterr().out
    assert CANARY in private_failure.read_text()
    assert not (commands.args.run_dir / "qwen" / "complete.json").exists()
    assert all(p.read_bytes() == original for p, original in commands.before.items())
