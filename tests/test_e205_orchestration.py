"""Command-level gates using synthetic cache transports, never model inference."""
import json
from types import SimpleNamespace

import pytest

from pact import e206
from pact import e206_evaluation
from pact.data import Example
from pact.e206_protocol import ProtocolError, sha256_file
from pact.local_backend import CacheMiss


def test_partial_second_model_never_reaches_labels_or_scoring(tmp_path, monkeypatch):
    items = [Example(f"synthetic-{i}", "Synthetic text", "Synthetic action", scenario_group=f"group-{i}")
             for i in range(5)]
    ctx = {"items": items, "candidates": [1, 3], "targets": {}, "frozen": {}}
    prereg = {"deployments": {"qwen": {}, "ministral": {}}}
    monkeypatch.setattr(e206, "bound_context", lambda _: (prereg, ctx))

    class FakeBackend:
        def __init__(self, name, *_args, **_kwargs):
            self.name = name

    calls = []

    def response(backend, item, *_):
        calls.append((backend.name, item.example_id))
        if backend.name == "qwen" and item.example_id == "synthetic-4":
            raise CacheMiss("synthetic missing cache at the end of the second model")
        return SimpleNamespace(output={"synthetic": True}, secs=0, input_tokens=1,
                               output_tokens=1, extra={})

    def prohibited(*_args, **_kwargs):
        raise AssertionError("incomplete collection reached gold or evaluation")

    monkeypatch.setattr(e206, "LocalBackend", FakeBackend)
    monkeypatch.setattr(e206, "task_risk", response)
    monkeypatch.setattr(e206, "task_verify", response)
    monkeypatch.setattr(e206, "load_split", prohibited)
    monkeypatch.setattr(e206_evaluation, "evaluate", prohibited)
    args = SimpleNamespace(prereg=tmp_path / "unused-prereg.json", run_dir=tmp_path, out=tmp_path / "report.json")
    with pytest.raises(CacheMiss, match="second model"):
        e206.evaluate_command(args)
    assert len([name for name, _ in calls if name == "ministral"]) == 7
    assert not args.out.exists()


def test_bound_context_refuses_changed_source_before_any_collection(tmp_path, monkeypatch):
    path = tmp_path / "prereg.json"
    path.write_text(json.dumps({"schema_version": "e206-local-preregistration-v1",
                                "provenance": {"source_sha256": {"module.py": "a" * 64}}}))
    monkeypatch.setattr(e206, "context", lambda: {})
    monkeypatch.setattr(e206, "provenance", lambda _: {"source_sha256": {"module.py": "b" * 64}})
    with pytest.raises(ProtocolError, match="source_sha256"):
        e206.bound_context(path)


def test_selection_refuses_status_only_report_without_prediction_coverage(tmp_path, monkeypatch):
    prereg_path = tmp_path / "prereg.json"
    prereg_path.write_text("{}")
    prereg = {"provenance": {"item_ids": ["synthetic-a", "synthetic-b"],
                              "verification_ids": ["synthetic-a"]},
              "deployments": {"qwen": {}, "ministral": {}}}
    monkeypatch.setattr(e206, "bound_context", lambda _: (prereg, {}))
    report = {"status": "exploration-complete", "preregistration_sha256": sha256_file(prereg_path),
              "selection_scores": {"symbolic": {"score": .7, "calls_per_item": 1}},
              "selected": "symbolic", "selected_refit": None, "cache_sha256": {}}
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report))
    args = SimpleNamespace(prereg=prereg_path, report=report_path, out=tmp_path / "selection.json")
    with pytest.raises(ProtocolError):
        e206.select(args)
    assert not args.out.exists()
