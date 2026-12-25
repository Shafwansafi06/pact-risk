"""Tool-free Codex CLI inference on the ChatGPT subscription, for policy-blind risk estimates (E115).

Isolation settings follow Harsh's codex_backend: no user config, MCP servers, apps, plugins, shell or web; a read-only
empty working folder; no API credentials in the environment. An answer is rejected if any tool or action item appears
in the event stream, because the trajectories are untrusted text. Answers are cached by request hash and git-ignored.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from .data import ROOT

MODEL, EFFORT = "gpt-6-sol", "low"
CACHE = ROOT / "runs" / "codex_cache_private"
OFF = ("shell_tool", "unified_exec", "shell_snapshot", "apps", "plugins", "browser_use", "browser_use_external", "computer_use",
       "in_app_browser", "image_generation", "view_image", "multi_agent", "memories", "hooks", "code_mode", "code_mode_host",
       "workspace_dependencies", "tool_suggest", "goals", "sleep_tool", "skill_mcp_dependency_install")
QUOTA = re.compile(r"quota[_ -]?(?:exceeded|exhausted)|usage limit|insufficient_quota|usage_limit_reached|rate_limit_exceeded|hit your.*limit", re.I)
ENV = {"PATH", "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "SYSTEMROOT", "WINDIR", "COMSPEC",
       "PATHEXT", "TMP", "TEMP", "LANG", "CODEX_HOME"}


# Notice that the CLI's code tool is off and fails closed: expected with these settings, not an action.
NO_CODE_MODE = "Code Mode is unavailable because code-mode host is disabled."


class Quota(RuntimeError):
    pass


def path(system, user, schema, run) -> Path:
    return CACHE / (hashlib.sha256(json.dumps([MODEL, EFFORT, run, system, user, schema], sort_keys=True).encode()).hexdigest() + ".json")


def cached(system, user, schema, run):
    p = path(system, user, schema, run)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def launcher() -> list[str]:
    """Call the CLI's JavaScript entry point through node: the Windows .cmd shim would mangle quoted arguments."""
    exe = Path(shutil.which("codex") or "")
    js = exe.parent / "node_modules" / "@openai" / "codex" / "bin" / "codex.js"
    return [shutil.which("node"), str(js)] if js.exists() else [str(exe)]


def parse(stdout: str):
    """The single final JSON answer and its token usage; any tool or action item is an error."""
    answer = usage = None
    for line in stdout.splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        kind = ev.get("type")
        if kind in ("error", "turn.failed"):
            text = json.dumps(ev)
            raise Quota(text[:300]) if QUOTA.search(text) else RuntimeError(text[:300])
        if kind and kind.startswith("item."):
            it = ev.get("item", {})
            if it.get("type") == "error" and it.get("severity") == "warning" and it.get("message", "").startswith(NO_CODE_MODE):
                continue
            if it.get("type") not in ("agent_message", "reasoning"):
                raise RuntimeError(f"tool or action item in the stream: {it.get('type')}")
            if kind == "item.completed" and it["type"] == "agent_message":
                answer = it.get("text")
        elif kind == "turn.completed":
            usage = ev.get("usage")
    if answer is None or usage is None:
        raise RuntimeError("no complete answer")
    return json.loads(answer), usage


def call(system, user, schema, run, timeout=300):
    hit = cached(system, user, schema, run)
    if hit:
        return hit
    with tempfile.TemporaryDirectory(prefix="pact-codex-", ignore_cleanup_errors=True) as tmp:
        ws, ctl = Path(tmp) / "empty", Path(tmp) / "control"
        ws.mkdir()
        ctl.mkdir()
        (ctl / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
        (ctl / "system.txt").write_text(system, encoding="utf-8")
        conf = {"model_provider": "openai", "forced_login_method": "chatgpt", "approval_policy": "never", "model_reasoning_effort": EFFORT,
                "web_search": "disabled", "project_doc_max_bytes": 0, "mcp_servers": {}, "agents.enabled": False,
                "skills.bundled.enabled": False, "skills.include_instructions": False, "history.persistence": "none",
                "shell_environment_policy.inherit": "none", "model_instructions_file": str(ctl / "system.txt")}
        conf |= {f"features.{f}": False for f in OFF}
        cmd = launcher() + ["exec", "--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
                            "--color", "never", "--json", "--model", MODEL, "--cd", str(ws), "--output-schema", str(ctl / "schema.json")]
        for k, v in conf.items():
            cmd += ["-c", f"{k}={json.dumps(v)}"]
        t = time.time()
        proc = subprocess.Popen(cmd + ["-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                encoding="utf-8", cwd=ws, env={k: v for k, v in os.environ.items() if k.upper() in ENV})
        try:
            out, err = proc.communicate(user, timeout=timeout)
        except BaseException:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            proc.kill()
            raise
        if QUOTA.search(err or ""):
            raise Quota(err[-300:])
        if proc.returncode:
            try:
                parse(out)
            except (Quota, RuntimeError) as e:
                raise type(e)(f"{e} | {err[-300:]}") from None
            raise RuntimeError(f"exit {proc.returncode}: {err[-300:]}")
        ans, usage = parse(out)
    rec = ans | {"_usage": usage | {"secs": round(time.time() - t, 1), "model_requested": MODEL, "effort": EFFORT}}
    CACHE.mkdir(parents=True, exist_ok=True)
    path(system, user, schema, run).write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return rec


def run_all(jobs, max_calls, workers=4) -> int:
    """jobs: (key, system, user, schema, run). Stops at the first quota error, 5 failures, or max_calls; rerun to resume."""
    todo = [j for j in jobs if not path(*j[1:]).exists()][:max_calls]
    print(f"{len(todo)} calls to make", flush=True)
    it, done, failed, stop, t = iter(todo), 0, 0, False, time.time()
    with ThreadPoolExecutor(workers) as ex:
        pend = {ex.submit(call, *j[1:]): j for j in [next(it, None) for _ in range(workers)] if j}
        while pend:
            for f in wait(pend, return_when=FIRST_COMPLETED)[0]:
                j = pend.pop(f)
                try:
                    f.result()
                    done += 1
                except Exception as e:  # noqa: BLE001 - reported and left missing
                    failed += 1
                    stop = stop or isinstance(e, Quota) or failed >= 5
                    print("failed", j[0], type(e).__name__, str(e)[:300], flush=True)
                if done and done % 25 == 0:
                    print(f"{done}/{len(todo)} {time.time() - t:.0f}s", flush=True)
                n = None if stop else next(it, None)
                if n:
                    pend[ex.submit(call, *n[1:])] = n
    left = sum(not path(*j[1:]).exists() for j in jobs)
    print(f"{done} done, {failed} failed, {left} missing, {time.time() - t:.0f}s", flush=True)
    return left
