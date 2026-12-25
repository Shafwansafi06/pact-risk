"""Run genuine local inference on 20 original, unlabelled deployment examples.

Usage: PYTHONPATH=src python scripts/e205_smoke.py --deployment <json> --name <name>
       --base-url http://127.0.0.1:18081/v1 --out runs/e205/synthetic/<name>

The fixed case order alternates risk and verifier tasks. This checks both schemas
ten times without evaluating or optimizing prediction accuracy.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows has no resource module; launcher reports server memory.
    resource = None

from e205_synthetic_cases import examples
from pact.backends import task_risk, task_verify
from pact.data import ROOT
from pact.e205_protocol import policy_targets
from pact.estimators import llm as L
from pact.local_backend import LocalBackend, digest, publish_json
from pact.policy import Policy
from pact import rare_verifier as RV

PAUSED_EXIT_CODE = 75


def pause_if_requested(marker, output, manifest, records, started):
    """Checkpoint only at a case boundary, without reserving another attempt."""
    if marker is None or not marker.exists():
        return False
    target = output / f"pause-{time.time_ns()}.json"
    checkpoint = {**manifest, "status": "paused", "eligible": False,
                  "completed_cases": len(records), "records": list(records),
                  "wall_seconds": time.monotonic() - started,
                  "pause_marker": marker.name,
                  "note": "Incomplete synthetic qualification; no final report was published."}
    publish_json(target, checkpoint)
    print(json.dumps({"status": "paused", "completed_cases": len(records),
                      "eligible": False, "pause_record": target.name}), flush=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--pause-file", type=Path,
                        help="Pause between cases when this explicit marker exists; exit 75 without a final report")
    args = parser.parse_args()
    deployment = json.loads(args.deployment.read_text())
    if "models" in deployment:
        deployment = deployment["models"][args.name]
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    backend = LocalBackend(args.name, deployment, args.base_url, output / "cache", call=True,
                           timeout=180, retries=1, max_attempts=40,
                           failure_log=output / "failures.jsonl")
    targets = policy_targets(Policy.load(ROOT / "policies/illustrative-v1.json"))
    cases = examples()
    manifest = {"kind": "original synthetic deployment test, no research labels",
                "cases_sha256": digest([e.__dict__ for e in cases]),
                "deployment": deployment, "n_cases": 20,
                "task_schedule": "odd case risk; even case verifier",
                "eligibility": "all 20 complete valid responses, <=2 attempts/case, no truncation",
                "accuracy_evaluated": False}
    if not (output / "manifest.json").exists():
        publish_json(output / "manifest.json", manifest)
    elif json.loads((output / "manifest.json").read_text()) != manifest:
        raise RuntimeError("synthetic manifest changed; use a separate run directory")
    started = time.monotonic()
    records = []
    for i, item in enumerate(cases, 1):
        if pause_if_requested(args.pause_file, output, manifest, records, started):
            return PAUSED_EXIT_CODE
        kind = "risk" if i % 2 else "verify"
        try:
            context = backend.audit_context(L.RISK_SYSTEM, L._traj(item)) if kind == "risk" else \
                backend.audit_context(RV.SYSTEM, RV.user_prompt(item, targets))
            result = task_risk(backend, item) if kind == "risk" else task_verify(backend, item, targets)
            categorical = result.output["severity" if kind == "risk" else "severity_band"]
            record = {"example_id": item.example_id, "task": kind, "status": "valid",
                      "cached": result.cached, "input_tokens": result.input_tokens,
                      "output_tokens": result.output_tokens, "secs": result.secs,
                      "raw_categorical_mass": sum(categorical.values()), "context": context,
                      "extra": result.extra}
        except (RuntimeError, ValueError) as error:
            record = {"example_id": item.example_id, "task": kind, "status": "failed", "error": str(error)}
        records.append(record)
        print(json.dumps(record), flush=True)
        if args.stop_on_failure and record["status"] == "failed":
            raise RuntimeError("deployment smoke stopped at the first failed case; see failure log")
    valid = [r for r in records if r["status"] == "valid"]
    durations = [r["secs"] for r in valid]
    report = {**manifest, "records": records, "valid": len(valid), "failed": len(records) - len(valid),
              "eligible": len(valid) == 20, "wall_seconds": time.monotonic() - started,
              "latency_median_seconds": statistics.median(durations) if durations else None,
              "latency_max_seconds": max(durations) if durations else None,
              "attempts_this_execution": backend.attempts, "api_expenditure_usd": 0,
              "client_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None,
              "server_memory": "recorded independently by the runtime launcher; client RSS is not model RAM"}
    publish_json(output / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("records", "deployment")}), flush=True)
    return 0 if report["eligible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
