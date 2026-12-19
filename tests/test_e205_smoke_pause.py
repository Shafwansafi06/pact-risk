"""A requested technical pause must not spend another inference attempt."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("pause_before_first", [False, True])
def test_smoke_pause_prevents_next_inference_and_final_report(tmp_path, monkeypatch, pause_before_first):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    spec = importlib.util.spec_from_file_location("e205_smoke_pause_subject", root / "scripts/e205_smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "synthetic"
    marker = tmp_path / "pause.request"
    deployment = tmp_path / "deployment.json"
    deployment.write_text("{}")
    calls = []
    if pause_before_first:
        marker.write_text("pause")

    class FakeBackend:
        def __init__(self, *args, **kwargs):
            self.attempts = 0

        def audit_context(self, *args):
            calls.append("context")
            return {}

    def risk(backend, example):
        calls.append("risk")
        backend.attempts += 1
        marker.write_text("pause after this completed case")
        return SimpleNamespace(output={"severity": {"none": 1.0}}, cached=False,
                               input_tokens=1, output_tokens=1, secs=0.01, extra={})

    def forbidden_verifier(*args):
        pytest.fail("a pause must prevent the next verifier inference")

    monkeypatch.setattr(module, "LocalBackend", FakeBackend)
    monkeypatch.setattr(module, "task_risk", risk)
    monkeypatch.setattr(module, "task_verify", forbidden_verifier)
    monkeypatch.setattr("sys.argv", ["e205_smoke.py", "--deployment", str(deployment),
                                     "--name", "qwen", "--base-url", "http://127.0.0.1:18081/v1",
                                     "--out", str(output), "--pause-file", str(marker)])
    assert module.main() == 75
    assert calls == ([] if pause_before_first else ["context", "risk"])
    assert not (output / "report.json").exists()
    checkpoints = list(output.glob("pause-*.json"))
    assert len(checkpoints) == 1
    checkpoint = json.loads(checkpoints[0].read_text())
    assert checkpoint["status"] == "paused"
    assert checkpoint["eligible"] is False
    assert checkpoint["completed_cases"] == (0 if pause_before_first else 1)
    assert len(checkpoint["records"]) == checkpoint["completed_cases"]
