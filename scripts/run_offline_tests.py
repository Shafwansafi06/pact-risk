"""Run the complete suite with live network/model subprocesses prohibited.

Permitted subprocesses are only OpenSSL for temporary synthetic custody keys,
ldconfig for library discovery, and the exact Python timeout-test programs.
The JSON receipt includes source hashes, test counts and observed block attempts.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(ROOT / "src"))


def source_manifest():
    paths = [*ROOT.joinpath("src").rglob("*.py"), *ROOT.joinpath("tests").rglob("*.py"),
             *ROOT.joinpath("scripts").glob("*.py"), *ROOT.joinpath(".github").rglob("*.py"),
             *ROOT.joinpath(".github/workflows").glob("*.yml"), ROOT / "pyproject.toml"]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    parent = next(ast.literal_eval(node.value) for node in ast.parse(
        (ROOT / "tests/test_a13_timeout.py").read_text()).body
        if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "PARENT" for x in node.targets))
    descendant = "import time,pathlib; time.sleep(.8); pathlib.Path('descendant-survived.txt').write_text('bad')"
    allowed_python = {parent, "import sys; print(sys.stdin.read().upper())",
                      "import os; print(os.getcwd())", "import time; time.sleep(60)",
                      "import subprocess,sys,time; " + f"subprocess.Popen([sys.executable,'-c',{descendant!r}]); "
                      + "time.sleep(60)"}
    blocked = {"network": 0, "process": 0}

    def guard(event, values):
        if event in {"socket.connect", "socket.connect_ex", "socket.getaddrinfo"}:
            blocked["network"] += 1
            raise RuntimeError("Offline suite prohibited real network access")
        if event != "subprocess.Popen":
            return
        executable, command = values[:2]
        name = Path(executable).name
        if name in {"openssl", "ldconfig"}:
            return
        if (isinstance(command, (list, tuple)) and len(command) in {3, 4}
                and Path(command[0]).resolve() == Path(sys.executable).resolve()
                and command[1] == "-c" and command[2] in allowed_python):
            return
        blocked["process"] += 1
        raise RuntimeError("Offline suite prohibited an unapproved subprocess")

    before = source_manifest()
    sys.addaudithook(guard)
    import pytest
    started = time.monotonic()
    xml = args.out / "pytest.xml"
    code = pytest.main(["-q", str(ROOT / "tests"), f"--junitxml={xml}"])
    after = source_manifest()
    suites = ET.parse(xml).getroot().findall("testsuite") if xml.exists() else []
    counts = {key: sum(int(s.get(key, 0)) for s in suites) for key in ("tests", "failures", "errors", "skipped")}
    counts["passed"] = counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
    result = {"format": "pact-gpt-track-offline-tests-v1", "pytest_exit_code": int(code), "counts": counts,
              "seconds": time.monotonic() - started, "live_inference_blocked": True,
              "blocked_attempts": blocked, "source_before": before,
              "changed_during_run": sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))}
    (args.out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "source_before"}, indent=2))
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
