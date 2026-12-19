"""Run E206 and its verified llama.cpp server in one process namespace.

Some executors isolate loopback sockets per command. This wrapper launches the
model and Python client together, checks immutable deployment provenance before
any inference, records server RAM, and terminates the model when the client ends.
It never downloads models, contacts a hosted provider, or executes shell text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.request

# Keep Python's small matrix operations from competing with the model threadpool.
# llama.cpp's explicit --threads/--threads-batch values remain deployment-bound.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from pact.local_backend import LocalBackend, _NoRedirect, digest, loopback_url, publish_json
from pact.e206 import DEFAULT_PREREG, DEFAULT_RUN

ROOT = Path(__file__).resolve().parents[1]


class QualificationPaused(RuntimeError):
    """The synthetic client stopped cleanly before reserving its next case."""


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def stop_tree(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       capture_output=True, timeout=15)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)


def process_options():
    return ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == "nt" else {"start_new_session": True})


def server_command(args, deployment):
    if file_sha256(args.model_file) != deployment["file_sha256"]:
        raise ValueError("model file SHA-256 does not match the deployment")
    expected_runtime = deployment.get("runtime_binary_sha256")
    if not expected_runtime or file_sha256(args.server) != expected_runtime:
        raise ValueError("server executable SHA-256 does not match the deployment")
    flags = deployment.get("server_arguments")
    if not isinstance(flags, list) or not all(isinstance(item, str) for item in flags):
        raise ValueError("deployment must contain exact server_arguments")
    flags = list(flags)
    values = {"--model", "--alias", "--host", "--port", "--threads", "--threads-batch",
              "--ctx-size", "--parallel", "--device", "--reasoning", "--chat-template-kwargs"}
    switches = {"--no-context-shift", "--jinja", "--no-webui", "--no-ui", "--no-cache-prompt", "--perf"}
    parsed = {}
    index = 0
    while index < len(flags):
        key = flags[index]
        if key in parsed or key not in values | switches:
            raise ValueError(f"unexpected or duplicate server option: {key}")
        if key in switches:
            parsed[key] = True
            index += 1
        else:
            if index + 1 >= len(flags):
                raise ValueError(f"missing value for {key}")
            parsed[key] = flags[index + 1]
            index += 2
    if parsed.get("--model") != args.model_file.name:
        raise ValueError("model filename differs from deployment server_arguments")
    if parsed.get("--alias") != deployment["model_id"]:
        raise ValueError("server alias differs from deployment model identity")
    if not parsed.get("--no-context-shift") or parsed.get("--parallel") != "1":
        raise ValueError("E206 requires one server slot and disabled context shifting")
    if int(parsed.get("--ctx-size", 0)) != deployment["context_length"]:
        raise ValueError("server context differs from deployment")
    host, port = parsed.get("--host"), parsed.get("--port")
    url_host = f"[{host}]" if host and ":" in host else host
    if loopback_url(f"http://{url_host}:{port}/v1") != args.base_url:
        raise ValueError("server binding and loopback client URL differ")
    template_kwargs = json.loads(parsed.get("--chat-template-kwargs", "{}"))
    if template_kwargs != deployment["sampling"].get("chat_template_kwargs", {}):
        raise ValueError("server and client chat template options differ")
    flags[flags.index("--model") + 1] = str(args.model_file.resolve())
    return [str(args.server.resolve()), *flags]


def verify_existing_smoke(report, deployment, name, output, base_url):
    """Accept an earlier successful smoke only after revalidating all raw caches."""
    from e206_synthetic_cases import examples
    from pact.backends import task_risk, task_verify
    from pact.e206_protocol import policy_targets
    from pact.policy import Policy

    if report.get("deployment") != deployment or report.get("eligible") is not True:
        raise ValueError("existing synthetic report is ineligible or has different provenance")
    if report.get("valid") != 20 or report.get("failed") != 0:
        raise ValueError("existing synthetic report does not cover 20 successful cases")
    backend = LocalBackend(name, deployment, base_url, output / "cache", call=False)
    targets = policy_targets(Policy.load(ROOT / "policies/illustrative-v1.json"))
    cases = examples()
    if report.get("cases_sha256") != digest([item.__dict__ for item in cases]):
        raise ValueError("synthetic case definitions changed")
    if [r.get("example_id") for r in report.get("records", [])] != [e.example_id for e in cases]:
        raise ValueError("synthetic report ID coverage/order changed")
    for index, item in enumerate(cases, 1):
        if index % 2:
            task_risk(backend, item)
        else:
            task_verify(backend, item, targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "audit-context", "collect"), required=True)
    parser.add_argument("--model-file", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--name", choices=("qwen", "ministral"), required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18081/v1")
    parser.add_argument("--synthetic-dir", type=Path, default=ROOT / "runs/e206/synthetic")
    parser.add_argument("--context-dir", type=Path, default=ROOT / "runs/e206/deployments")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    parser.add_argument("--runtime-dir", type=Path, default=ROOT / "runs/e206/runtime")
    parser.add_argument("--timeout-seconds", type=int, default=21600)
    args = parser.parse_args()
    if not 1 <= args.timeout_seconds <= 86400:
        raise ValueError("client timeout must be between one second and 24 hours")
    args.base_url = loopback_url(args.base_url)
    deployment = json.loads(args.deployment.read_text(encoding="utf-8"))
    if args.phase == "collect":
        prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
        if prereg.get("deployments", {}).get(args.name) != deployment:
            raise ValueError("deployment differs from the frozen preregistration")
    command = server_command(args, deployment)
    args.runtime_dir.mkdir(parents=True, exist_ok=True)
    invocation = f"{args.name}-{args.phase}-{time.time_ns()}"
    logfile = args.runtime_dir / f"{invocation}.log"
    evidence = {"name": args.name, "phase": args.phase, "deployment_sha256": digest(deployment),
                "server_arguments": deployment["server_arguments"], "api_expenditure_usd": 0,
                "client_timeout_seconds": args.timeout_seconds,
                "gpu_offload": command[command.index("--device") + 1] != "none",
                "rss_measurement": "Linux /proc server VmHWM; unavailable on other platforms",
                "server_peak_rss_bytes": None, "server_cpu_seconds": None,
                "logical_cpus_reported": os.cpu_count(), "dedicated_cpu_quota": "not established",
                "python_openblas_threads": 1, "python_omp_threads": 1,
                "status": "starting"}
    finished = threading.Event()
    server = client = monitor = None
    started = time.monotonic()
    checkpoint = args.runtime_dir / f"{invocation}.checkpoint.json"

    def monitor_memory():
        last_checkpoint = 0.0
        while not finished.wait(0.5):
            try:
                for line in Path(f"/proc/{server.pid}/status").read_text().splitlines():
                    if line.startswith("VmHWM:"):
                        peak = int(line.split()[1]) * 1024
                        evidence["server_peak_rss_bytes"] = max(evidence["server_peak_rss_bytes"] or 0, peak)
                fields = Path(f"/proc/{server.pid}/stat").read_text().rsplit(")", 1)[1].split()
                evidence["server_cpu_seconds"] = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
                if time.monotonic() - last_checkpoint >= 5:
                    snapshot = {**evidence, "checkpoint_only": True,
                                "wall_seconds": time.monotonic() - started}
                    pending = checkpoint.with_suffix(".tmp")
                    pending.write_text(json.dumps(snapshot, sort_keys=True, allow_nan=False) + "\n",
                                       encoding="utf-8")
                    os.replace(pending, checkpoint)
                    last_checkpoint = time.monotonic()
            except OSError:
                pass

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    endpoint = args.base_url.removesuffix("/v1")
    try:
        with logfile.open("wb") as log:
            server = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                      stderr=subprocess.STDOUT, **process_options())
            monitor = threading.Thread(target=monitor_memory, daemon=True)
            monitor.start()
            for _ in range(240):
                if server.poll() is not None:
                    raise RuntimeError(f"local server exited with status {server.returncode}; inspect {logfile.name}")
                try:
                    with opener.open(endpoint + "/health", timeout=1) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("local server did not become healthy")
            evidence["load_seconds"] = time.monotonic() - started
            with opener.open(endpoint + "/props", timeout=10) as response:
                props = json.load(response)
            template = props["chat_template"]
            template_hash = hashlib.sha256(template.encode()).hexdigest()
            if template_hash != deployment.get("native_chat_template_sha256"):
                raise ValueError("native chat template differs from the deployment")
            if props.get("model_alias") != deployment["model_id"]:
                raise ValueError("running server alias differs from the deployment")
            if props.get("default_generation_settings", {}).get("n_ctx") != deployment["context_length"]:
                raise ValueError("running server context differs from the deployment")
            date = deployment["sampling"].get("chat_template_kwargs", {}).get("date_string")
            if "strftime_now" in template and not date:
                raise ValueError("date-dependent chat template requires a frozen date_string")
            evidence.update(native_chat_template_sha256=template_hash,
                            native_template_uses_clock="strftime_now" in template,
                            frozen_date_string=date, runtime_build_info=props.get("build_info"))
            evidence["status"] = "running"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT / "src")
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["OMP_NUM_THREADS"] = "1"

            def run_client(arguments):
                nonlocal client
                client = subprocess.Popen([sys.executable, "-u", *arguments], cwd=ROOT, env=env,
                                          **process_options())
                result = client.wait(timeout=args.timeout_seconds)
                if args.phase == "smoke" and result == 75:
                    raise QualificationPaused("Synthetic qualification paused at an explicit marker; remove it to resume")
                if result:
                    raise RuntimeError(f"E206 client exited with status {result}")

            if args.phase == "smoke":
                output = args.synthetic_dir / args.name
                report_path = output / "report.json"
                if report_path.exists():
                    verify_existing_smoke(json.loads(report_path.read_text()), deployment, args.name, output,
                                          args.base_url)
                    print(json.dumps({"synthetic_cache_revalidated": args.name, "n_cases": 20}), flush=True)
                else:
                    run_client([str(ROOT / "scripts/e206_smoke.py"), "--deployment", str(args.deployment.resolve()),
                                "--name", args.name, "--base-url", args.base_url, "--out", str(output.resolve()),
                                "--stop-on-failure", "--pause-file", str((output / "pause.request").resolve())])
            if args.phase in ("smoke", "audit-context"):
                target = args.context_dir / f"{args.name}-context.json"
                if target.exists():
                    previous = json.loads(target.read_text())
                    if previous.get("deployment") != deployment or previous.get("passed") is not True:
                        raise ValueError("existing context audit has different provenance or did not pass")
                    print(json.dumps({"context_audit_reused": args.name}), flush=True)
                else:
                    run_client(["-m", "pact.e206", "audit-context", "--deployment", str(args.deployment.resolve()),
                                "--name", args.name, "--base-url", args.base_url, "--out", str(target.resolve())])
            elif args.phase == "collect":
                run_client(["-m", "pact.e206", "collect", "--name", args.name, "--base-url", args.base_url,
                            "--prereg", str(args.prereg.resolve()), "--run-dir", str(args.run_dir.resolve()), "--call"])
            evidence["status"] = "completed"
    except QualificationPaused as error:
        evidence["status"] = "paused"
        evidence["error_type"] = type(error).__name__
        evidence["error"] = str(error)
        return 75
    except BaseException as error:
        evidence["status"] = "failed"
        evidence["error_type"] = type(error).__name__
        evidence["error"] = str(error)
        raise
    finally:
        if client is not None:
            stop_tree(client)
        if server is not None:
            stop_tree(server)
        finished.set()
        if monitor is not None:
            monitor.join(timeout=5)
        evidence["wall_seconds"] = time.monotonic() - started
        publish_json(args.runtime_dir / f"{invocation}.json", evidence)
        checkpoint.unlink(missing_ok=True)
        print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
