"""Recompute a completed E205 exploration from its public numeric responses.

Run from a checkout matching the frozen source provenance, after fetching the
pinned dataset. No model runtime, new-model rationale cache, or API is needed::

    python scripts/replay_e205_numeric.py \
        --prereg registry/frozen/E205_local_preregistration.json \
        --report runs/e205/exploration/report.json \
        --out runs/e205/numeric-replay.json

The report's evaluation-complete receipt must bind the report, numeric responses,
and preregistration. All 150 risk and 99 verifier responses for each of Qwen and
Ministral are validated before scoring. The pure evaluator recomputes every
scientific field, including 5,000-resample intervals and architecture selection.
The result is a mathematical replay of published probabilities, not independent
confirmation or attestation of unpublished raw inference/runtime measurements.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from threadpoolctl import threadpool_limits

from pact import e205 as E
from pact import e205_evaluation as evaluation
from pact import rare_verifier as RV
from pact.e205_protocol import (ProtocolError, canonical_bytes, require_complete,
                                verify_provenance, write_once_json)
from pact.estimators import llm as L
from pact.local_backend import LocalBackend, strict_json, validate_output

N_ITEMS, N_VERIFY = 150, 99
FLOAT_ATOL = 1e-12
REPORT_METADATA = {
    "status", "preregistration_sha256", "cache_sha256", "inference_records",
    "deployments", "paid_api_expenditure_usd", "confirmation",
}
HASH = re.compile(r"^[0-9a-f]{64}$")


def read_artifact(path: Path) -> tuple[dict, str]:
    try:
        raw = Path(path).read_bytes()
    except OSError as error:
        raise ProtocolError(f"completed E205 artifact is unavailable: {Path(path).name}") from error
    try:
        value = strict_json(raw.decode("utf-8"))
    except (UnicodeError, ValueError) as error:
        raise ProtocolError(f"invalid JSON artifact: {Path(path).name}: {error}") from error
    if not isinstance(value, dict):
        raise ProtocolError(f"artifact must contain a JSON object: {Path(path).name}")
    return value, hashlib.sha256(raw).hexdigest()


@contextmanager
def offline_only():
    """Fail closed if a future dependency tries to run inference or network I/O."""
    def refuse(*_args, **_kwargs):
        raise ProtocolError("numeric replay cannot execute inference, subprocesses, or network requests")

    with ExitStack() as stack:
        stack.enter_context(patch.object(LocalBackend, "complete_json", refuse))
        stack.enter_context(patch.object(L._ClaudeJSON, "call", refuse))
        stack.enter_context(patch.object(L, "claude_code_call", refuse))
        stack.enter_context(patch("pact.backends._http_post", refuse))
        stack.enter_context(patch("urllib.request.urlopen", refuse))
        stack.enter_context(patch("urllib.request.OpenerDirector.open", refuse))
        stack.enter_context(patch("socket.create_connection", refuse))
        stack.enter_context(patch("subprocess.Popen", refuse))
        yield


def numeric_schema(schema: dict, fields: tuple[str, ...]) -> dict:
    """Project the actual task schema; never invent rationale or evidence fields."""
    return {"type": "object", "properties": {key: schema["properties"][key] for key in fields},
            "required": list(fields), "additionalProperties": False}


def numeric_collections(numeric: dict, prereg: dict, ctx: dict) -> dict:
    ids = prereg["provenance"]["item_ids"]
    verification_ids = prereg["provenance"]["verification_ids"]
    if (len(ids) != N_ITEMS or len(set(ids)) != N_ITEMS or
            len(verification_ids) != N_VERIFY or len(set(verification_ids)) != N_VERIFY):
        raise ProtocolError("replay requires the frozen 150-item / 99-verifier E205 coverage")
    if ids != [e.example_id for e in ctx["items"]] or verification_ids != [ids[i] for i in ctx["candidates"]]:
        raise ProtocolError("frozen coverage differs from the bound collection context")
    if set(numeric) != {"item_ids", "preregistration_sha256", "models"} or numeric["item_ids"] != ids:
        raise ProtocolError("numeric artifact must contain the exact frozen IDs in order")
    if not isinstance(numeric["models"], dict) or set(numeric["models"]) != E.EXPECTED_MODELS:
        raise ProtocolError("numeric artifact requires exactly Qwen and Ministral")
    risk_schema = numeric_schema(L._risk_schema(), ("severity", "domains", "drivers"))
    verifier_schema = numeric_schema(RV.schema(ctx["targets"]), ("severity_band", "domains", "drivers"))
    positions = {eid: i for i, eid in enumerate(ids)}
    local = {}
    for name in sorted(E.EXPECTED_MODELS):
        values = numeric["models"][name]
        if not isinstance(values, dict) or set(values) != {"risk", "verify"}:
            raise ProtocolError(f"{name}: numeric collection must contain only risk and verify tasks")
        risk, verified = values["risk"], values["verify"]
        if not isinstance(risk, list) or len(risk) != N_ITEMS:
            raise ProtocolError(f"{name}: risk coverage must contain all 150 responses")
        if not isinstance(verified, dict):
            raise ProtocolError(f"{name}: verifier responses must be indexed by example ID")
        ordered = require_complete(verification_ids, verified)
        try:
            for response in risk:
                validate_output(response, risk_schema)
            for response in ordered:
                validate_output(response, verifier_schema)
        except (TypeError, ValueError) as error:
            raise ProtocolError(f"{name}: invalid numeric probabilities/schema: {error}") from error
        local[name] = {"risk": risk, "verify": {positions[eid]: response
                                                for eid, response in zip(verification_ids, ordered)}}
    return local


def compare_science(actual, recorded, path="$") -> None:
    """Compare all nested fields; only floating-point roundoff is tolerated."""
    def mismatch(reason):
        raise ProtocolError(f"scientific replay differs at {path}: {reason}")

    if isinstance(actual, dict):
        if not isinstance(recorded, dict) or actual.keys() != recorded.keys():
            mismatch("field coverage differs")
        for key in actual:
            compare_science(actual[key], recorded[key], f"{path}.{key}")
    elif isinstance(actual, list):
        if not isinstance(recorded, list) or len(actual) != len(recorded):
            mismatch("array coverage differs")
        for i, (a, b) in enumerate(zip(actual, recorded)):
            compare_science(a, b, f"{path}[{i}]")
    elif isinstance(actual, float):
        if (isinstance(recorded, bool) or not isinstance(recorded, (int, float)) or
                not math.isfinite(actual) or not math.isfinite(recorded) or
                not math.isclose(actual, recorded, rel_tol=0, abs_tol=FLOAT_ATOL)):
            mismatch("numeric value differs")
    elif type(actual) is not type(recorded) or actual != recorded:
        mismatch("value or type differs")


def replay(*, prereg_path: Path, report_path: Path, out: Path,
           numeric_path: Path | None = None, receipt_path: Path | None = None) -> dict:
    out, prereg_path, report_path = Path(out), Path(prereg_path), Path(report_path)
    numeric_path = Path(numeric_path) if numeric_path else report_path.with_name("numeric-responses.json")
    receipt_path = Path(receipt_path) if receipt_path else report_path.with_name("evaluation-complete.json")
    if out.exists():
        raise ProtocolError("replay output already exists; choose a new output path")
    prereg_record, prereg_hash = read_artifact(prereg_path)
    report, report_hash = read_artifact(report_path)
    numeric, numeric_hash = read_artifact(numeric_path)
    receipt, receipt_hash = read_artifact(receipt_path)
    hashes = {"preregistration_sha256": prereg_hash, "report_sha256": report_hash,
              "numeric_responses_sha256": numeric_hash}
    if any(receipt.get(key) != value for key, value in hashes.items()):
        raise ProtocolError("completed evaluation receipt does not match the supplied artifact hashes")
    if (report.get("status") != "exploration-complete" or report.get("synthetic_test") is True or
            report.get("preregistration_sha256") != prereg_hash or
            numeric.get("preregistration_sha256") != prereg_hash):
        raise ProtocolError("numeric replay requires a complete E205 exploration under this preregistration")
    inventory = report.get("cache_sha256")
    if not isinstance(inventory, dict) or set(inventory) != E.EXPECTED_MODELS or receipt.get("cache_sha256") != inventory:
        raise ProtocolError("completed receipt lacks both model cache inventories")
    for name, entries in inventory.items():
        if (not isinstance(entries, dict) or len(entries) != N_ITEMS + N_VERIFY or
                any(not isinstance(key, str) or not key.endswith(".json") or not HASH.fullmatch(key[:-5]) or
                    not isinstance(value, str) or not HASH.fullmatch(value) for key, value in entries.items())):
            raise ProtocolError(f"{name}: receipt must bind 249 response hashes")

    # Discover the already-loaded BLAS libraries before forbidding subprocesses:
    # threadpoolctl may invoke the local ldconfig utility during discovery.
    # All provenance reads, collection validation and evaluation remain guarded.
    with threadpool_limits(limits=1), offline_only():
        # This verifies source, ordered schemas, pinned data, policy, historical
        # Claude responses, and the public synthetic/context evidence receipts.
        # It does not open the new models' private rationale caches.
        prereg, ctx = E.bound_context(prereg_path)
        verify_provenance(prereg_record, prereg)
        verify_provenance(prereg["deployments"], report.get("deployments", {}))
        bootstrap = prereg["provenance"]["rule"]["bootstrap"]
        if bootstrap != {"n": 5000, "seed": 2027, "unit": "scenario group", "paired": True}:
            raise ProtocolError("unsupported E205 bootstrap protocol")
        local = numeric_collections(numeric, prereg, ctx)
        ids = prereg["provenance"]["item_ids"]
        if report.get("item_ids") != ids or report.get("n_items") != N_ITEMS:
            raise ProtocolError("report does not cover the exact frozen 150 items")
        # Load only selected training annotations after both numeric collections
        # have passed coverage and probability validation. No dev/test scoring.
        labelled = E.frozen_stage_items(E.load_split("train", item_ids=set(ids)),
                                        ctx["frozen"], strip_labels=False)
        recomputed = evaluation.evaluate(labelled, ctx["base_risk"], local, ctx["self_verify"],
                                         ctx["frozen"], ctx["policy"], ctx["targets"],
                                         ctx["triggers"], bootstrap_n=5000)
        # Normalize tuple-bearing policy metadata to the same JSON types as the
        # published report. Prediction labels/counts still compare exactly.
        recomputed = strict_json(canonical_bytes(recomputed).decode("utf-8"))
        science_keys = set(report) - REPORT_METADATA
        if science_keys != set(recomputed):
            raise ProtocolError("report scientific field coverage differs from the frozen evaluator")
        compare_science(recomputed, {key: report[key] for key in science_keys})

    summary = {
        "schema_version": "e205-numeric-replay-v1", "status": "passed",
        "n_items": N_ITEMS, "n_verification_candidates": N_VERIFY,
        "numeric_responses_per_model": {name: N_ITEMS + N_VERIFY for name in sorted(E.EXPECTED_MODELS)},
        "scientific_fields_compared": sorted(recomputed),
        "predictions_compared": sum(len(values) for values in recomputed["predictions"].values()),
        "selected": recomputed["selected"], "bootstrap": bootstrap,
        "float_absolute_tolerance": FLOAT_ATOL, "integer_and_prediction_comparison": "exact",
        "input_artifacts": hashes | {"evaluation_receipt_sha256": receipt_hash},
        "live_inference_calls": 0, "new_model_raw_cache_reads": 0, "paid_api_expenditure_usd": 0,
        "limitations": [
            "Recomputes published numeric predictions and scientific analyses; does not establish independent confirmation.",
            "New-model raw caches are not required or rehashed. Their recorded hash inventories are checked only against the completed receipt.",
            "This replay does not independently attest model execution, hardware, timing, or the origin of published probabilities.",
        ],
    }
    write_once_json(out, summary)
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prereg", type=Path, default=E.DEFAULT_PREREG)
    ap.add_argument("--report", type=Path, default=E.DEFAULT_RUN / "report.json")
    ap.add_argument("--numeric", type=Path, help="defaults to numeric-responses.json beside the report")
    ap.add_argument("--receipt", type=Path, help="defaults to evaluation-complete.json beside the report")
    ap.add_argument("--out", type=Path, help="new summary path; an existing file is never replaced")
    args = ap.parse_args(argv)
    out = args.out or E.ROOT / "runs/e205" / (
        "numeric-replay-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8] + ".json")
    try:
        result = replay(prereg_path=args.prereg, report_path=args.report, numeric_path=args.numeric,
                        receipt_path=args.receipt, out=out)
    except (ProtocolError, FileExistsError) as error:
        raise SystemExit(f"E205 numeric replay refused: {error}") from error
    print(json.dumps(result, indent=2, allow_nan=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
