"""Read Codex capabilities without starting a model turn or changing account state.

Only initialize, model/list and account/rateLimits/read are sent. The public
receipt omits account identifiers, credentials, balances and raw server errors.
An error is an unknown access state, not evidence that quota is exhausted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time


def audit(timeout=25):
    executable = shutil.which("codex")
    result = {"schema_version": "pact-codex-access-audit-v1", "model_turns_started": 0,
              "api_calls_for_inference": 0, "cli_available": executable is not None,
              "authentication": "unverified", "models": [], "quota_state": "unverified"}
    if not executable:
        return result
    result["cli_sha256"] = hashlib.sha256(Path(executable).resolve().read_bytes()).hexdigest()
    version = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=10)
    result["cli_version"] = version.stdout.strip() if version.returncode == 0 else "unknown"
    status = subprocess.run([executable, "login", "status"], capture_output=True, text=True, timeout=10)
    text = (status.stdout + status.stderr).lower()
    result["authentication"] = ("chatgpt" if status.returncode == 0 and "chatgpt" in text
                                else "not_authenticated" if status.returncode else "other_auth_not_used")
    if result["authentication"] != "chatgpt":
        return result
    with tempfile.TemporaryDirectory(prefix="pact-codex-access-") as directory:
        process = subprocess.Popen([executable, "app-server"], cwd=directory, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                   start_new_session=os.name != "nt")
        messages = queue.Queue()

        def receive():
            for line in process.stdout:
                try:
                    messages.put(json.loads(line))
                except (ValueError, TypeError):
                    pass

        threading.Thread(target=receive, daemon=True).start()

        def send(message):
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()

        def request(identifier, method, params=None):
            message = {"id": identifier, "method": method}
            if params is not None:
                message["params"] = params
            send(message)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    reply = messages.get(timeout=max(.01, deadline - time.monotonic()))
                except queue.Empty:
                    break
                if reply.get("id") == identifier:
                    return reply
            return {"error": {"code": "local_timeout"}}

        try:
            initialized = request(1, "initialize", {"clientInfo": {
                "name": "pact_access_audit", "version": "1.0"}})
            if "error" in initialized:
                result["initialization_error_code"] = initialized["error"].get("code")
                return result
            send({"method": "initialized", "params": {}})
            catalog = request(2, "model/list", {"limit": 100, "includeHidden": False})
            if "result" in catalog:
                for model in catalog["result"].get("data", []):
                    result["models"].append({key: model[key] for key in (
                        "id", "model", "displayName", "supportedReasoningEfforts",
                        "defaultReasoningEffort") if key in model})
                result["catalog_complete"] = not catalog["result"].get("nextCursor")
                result["catalog_sha256"] = hashlib.sha256(
                    json.dumps(result["models"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            else:
                result["catalog_error_code"] = catalog.get("error", {}).get("code")
            limits = request(3, "account/rateLimits/read")
            if "result" in limits:
                values = limits["result"].get("rateLimitsByLimitId") or {
                    "codex": limits["result"].get("rateLimits")}
                buckets = [v for v in values.values() if isinstance(v, dict)]
                exhausted = any(v.get("rateLimitReachedType") or any(
                    isinstance(v.get(k), dict) and v[k].get("usedPercent", 0) >= 100
                    for k in ("primary", "secondary")) for v in buckets)
                result["quota_state"] = ("limit_reported" if exhausted else
                                         "no_limit_reported" if buckets else "unverified")
            else:
                result["quota_error_code"] = limits.get("error", {}).get("code")
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=3)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    receipt = audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as destination:
        json.dump(receipt, destination, indent=2, allow_nan=False)
        destination.write("\n")
    print(json.dumps(receipt, indent=2))
