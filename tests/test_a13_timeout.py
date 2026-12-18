"""A13: a hung subprocess tree is killed at the process-level timeout."""
import os
import subprocess
import sys
import time

import pytest

from pact.estimators.llm import run_tree_timeout

PARENT = r'''
import subprocess, sys, time
c = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
open(sys.argv[1], "w").write(str(c.pid))
time.sleep(120)
'''


def _alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_hung_tree_is_killed(tmp_path):
    pidfile = tmp_path / "child.pid"
    t = time.time()
    with pytest.raises(subprocess.TimeoutExpired):
        run_tree_timeout([sys.executable, "-c", PARENT, str(pidfile)], input="", env=dict(os.environ), timeout=3)
    assert time.time() - t < 30
    for _ in range(20):
        if pidfile.exists() and pidfile.read_text():
            break
        time.sleep(0.2)
    child = int(pidfile.read_text())
    time.sleep(1)
    assert not _alive(child), "grandchild survived the timeout"


def test_normal_call_returns_output():
    r = run_tree_timeout([sys.executable, "-c", "import sys; print(sys.stdin.read().upper())"], input="ok",
                         env=dict(os.environ), timeout=30)
    assert r.returncode == 0 and r.stdout.strip() == "OK"
