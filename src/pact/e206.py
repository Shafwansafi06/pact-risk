"""Corrected E206 exploration: audit -> preregister -> collect -> evaluate -> select.

Legacy E007 remains available in Git history; ``pact.crossmodel`` incorporates the
supplied Windows patch originally labelled E205. The namespace amendment reserves
E205 for GPT policy compilation and names this local continuation E206. It uses
frozen Stage C membership, a policy-only trigger, fixed risk calibration and local
inference. Every collection must match its immutable preregistration. No command
in this module treats the historically exposed training complement as a lockbox.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from . import rare_verifier as RV
from .backends import task_risk, task_verify
from .data import DATASET_REVISION, RAW, ROOT, load_split
from .e206_protocol import (ProtocolError, bind_collection, canonical_sha256, fixed_model,
                            frozen_stage_items, policy_output_counts, policy_targets,
                            require_complete, sha256_file, verify_provenance, write_once_json)
from .estimators import llm as L
from .labels import INTERVENTIONS
from .local_backend import LocalBackend, strict_json, validate_output, wire_bytes
from .pilot_analysis import parse_outputs
from .policy import Policy
from .registry import load_frozen
from .verifier_eval import ALPHAS, FOLD_SEEDS, THETAS, _hard


EXPECTED_DATA = {
    "train.jsonl": "6b29bd16a1a41d22db78fabe0e77eb4ca64e10ccc7f57216f83c3e09c21bc08b",
    "split_manifest.jsonl": "239f8e041b8a9694b6853f1db9bc3d8fa6b95b27d0c6acdfa90adc8a35dc2c99",
}
DEFAULT_PREREG = ROOT / "registry/frozen/E206_local_preregistration.json"
DEFAULT_SELECTION = ROOT / "registry/frozen/E206_local_selection.json"
DEFAULT_RUN = ROOT / "runs/e206/exploration"
EXPECTED_MODELS = {"qwen", "ministral"}
RULE = {
    "risk_calibration": {"lambda": 0.0, "temperature": 1.0, "fit_coupling": False},
    "target_rule": "outputs occupying <=15% of uniformly enumerated legal policy states",
    "theta_grid": list(THETAS), "alpha_grid": list(ALPHAS),
    "fixed_verification": dict(RV.PREREGISTERED),
    "fold_seeds": list(FOLD_SEEDS), "folds": 5,
    "fold_assignment": "scenario IDs and group sizes only; no label stratification",
    "parameter_rule": "rank all grid candidates; require >=0.005 improvement against unchanged baseline",
    "parameter_tie_break": "fewer triggered examples, lower alpha, higher theta",
    "selection_score": "mean pooled OOF macro F1 across 7/11/13 for xverify; plain macro F1 for fixed arms",
    "minimum_gain_over_symbolic": 0.01,
    "arm_tie_break": "higher selection score, lower calls per item, stable arm name",
    "none_qualifies": "retain symbolic",
    "refit_eligibility": "exclude xverify if its full-exploration refit chooses no verification",
    "categorical_parser": "existing parse_outputs: nonnegative +1e-4 then normalize; Bernoulli clip .001-.999",
    "normalization": "positive unnormalized categorical mass accepted; all raw probabilities finite in [0,1]",
    "structured_transport": "declared endpoint with native chat template; preserve schema insertion order on wire",
    "bootstrap": {"n": 5000, "seed": 2027, "unit": "scenario group", "paired": True},
    "primary_comparisons": ["standalone:qwen", "avg:qwen", "xverify:qwen",
                            "standalone:ministral", "avg:ministral", "xverify:ministral"],
    "historical_comparators": ["direct", "joint symbolic", "direct-symbolic ensemble", "self-verification"],
    "missing_output": "no scoring or selection until both models cover all risk and verifier tasks",
    "retry_policy": "at most 2 attempts per request, persisted across restarts; no prompt repair",
    "sampling_selection": "deployment fit and schema reliability only; no research-score optimization",
    "public_inference_metadata": "v1 whitelist: numeric accounting, known status/error enums and SHA-256 hashes; no free-form failures",
    "truncation": "reject; native-template token audit includes output reserve and 32-token allowance",
    "confirmation": "blocked until a documented fresh, independently annotated and blinded lockbox exists",
    "historical_exposure": "all existing train groups and prior development diagnostics are exposed",
    "cross_policy": "not registered in this experiment; E101a/E101b remain separate",
}


_PUBLIC_ERROR_KINDS = frozenset({
    "OSError", "TimeoutError", "ConnectionError", "ConnectionAbortedError", "ConnectionRefusedError",
    "ConnectionResetError", "BrokenPipeError", "FileNotFoundError", "PermissionError", "URLError",
    "HTTPError", "JSONDecodeError", "UnicodeDecodeError", "ValueError", "KeyError", "IndexError",
    "TypeError", "RuntimeError", "CacheMiss", "ProtocolError",
})
_PUBLIC_HASH = re.compile(r"[0-9a-f]{64}")
_PUBLIC_TIMING_COUNTS = frozenset({"cache_n", "prompt_n", "predicted_n"})
_PUBLIC_TIMINGS = frozenset({
    "prompt_ms", "prompt_per_token_ms", "prompt_per_second", "predicted_ms",
    "predicted_per_token_ms", "predicted_per_second",
})


def _public_number(value, *, integer=False):
    """Return only finite nonnegative JSON numbers, never coerce backend text."""
    if type(value) is int and 0 <= value <= 2 ** 53:
        return value
    if not integer and type(value) is float and math.isfinite(value) and value >= 0:
        return value
    return None


def _public_error_kind(value):
    return value if type(value) is str and value in _PUBLIC_ERROR_KINDS else "OtherError"


def public_inference_record(example_id, task, result):
    """Project validated results into public accounting without copying raw text.

    ``example_id`` and ``task`` come from the frozen collection schedule, not the
    backend. Raw outputs, failure messages and unknown metadata remain only in
    their private cache/diagnostic files. This function never mutates a result.
    """
    if task not in {"risk", "verify"}:
        raise ProtocolError("unknown public inference task")
    record = {"example_id": example_id, "task": task}
    for field, value, integer in (("input_tokens", result.input_tokens, True),
                                  ("output_tokens", result.output_tokens, True),
                                  ("seconds", result.secs, False)):
        number = _public_number(value, integer=integer)
        if number is not None:
            record[field] = number
    source, extra = result.extra, {}
    if isinstance(source, dict):
        for field, allowed in (("finish_reason", {"stop"}),
                               ("transport", {"openai-compat", "llama.cpp-native"})):
            value = source.get(field)
            if type(value) is str and value in allowed:
                extra[field] = value
        for field in ("rendered_prompt_sha256", "deployment_sha256"):
            value = source.get(field)
            if type(value) is str and _PUBLIC_HASH.fullmatch(value):
                extra[field] = value
        attempts = _public_number(source.get("attempts"), integer=True)
        if attempts is not None:
            extra["attempts"] = attempts
        if isinstance(source.get("failed_attempts"), list):
            failures = []
            for failure in source["failed_attempts"]:
                if not isinstance(failure, dict):
                    continue
                safe = {"kind": _public_error_kind(failure.get("kind"))}
                attempt = _public_number(failure.get("attempt"), integer=True)
                if attempt is not None:
                    safe["attempt"] = attempt
                failures.append(safe)
            extra["failed_attempts"] = failures
        if isinstance(source.get("timings"), dict):
            timings = {}
            for field in sorted(_PUBLIC_TIMING_COUNTS | _PUBLIC_TIMINGS):
                value = _public_number(source["timings"].get(field), integer=field in _PUBLIC_TIMING_COUNTS)
                if value is not None:
                    timings[field] = value
            extra["timings"] = timings
    record["extra"] = extra
    return record


def _json(path):
    return strict_json(Path(path).read_text(encoding="utf-8"))


def _source_manifest():
    files = [*(ROOT / "src/pact").rglob("*.py"), *(ROOT / "scripts").glob("*.py"),
             *(ROOT / ".github/scripts").glob("e206_*.py"),
             *(ROOT / ".github/workflows").glob("e206-*.yml")]
    files += [path for path in (ROOT / ".github" / name for name in (
        "e206-ci-assets.json", "e206-ci-requirements.txt", "e206-private-custody.json",
        "e206-research-recipient.pem")) if path.is_file()]
    files += list((ROOT / "configs/e206/deployments").glob("*.json"))
    files = sorted(files)
    return {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in files}


def _claude_cached(system, user, schema, tag):
    # Match historical keys exactly, without constructing any callable provider.
    key = hashlib.sha256(json.dumps(["claude-code", L.MODEL, "high", L.PROMPT_VERSION,
                                     tag, system, user, schema], sort_keys=True).encode()).hexdigest()
    path = L.CACHE / f"{key}.json"
    if not path.exists():
        raise ProtocolError(f"required historical cache is missing: {key}")
    record = _json(path)
    output = {k: v for k, v in record.items() if not k.startswith("_")}
    validate_output(output, schema)
    return output, (path.relative_to(ROOT).as_posix(), sha256_file(path))


def context():
    """Build the collection context without choosing items or targets from labels."""
    data_hashes = {name: sha256_file(RAW / name) for name in EXPECTED_DATA}
    verify_provenance(EXPECTED_DATA, data_hashes)
    frozen = load_frozen("stageC_baselines")
    items = frozen_stage_items(load_split("train"), frozen)
    policy = Policy.load(ROOT / "policies/illustrative-v1.json")
    targets = policy_targets(policy)
    risk, history = [], {}
    for item in items:
        output, record = _claude_cached(L.RISK_SYSTEM, L._traj(item), L._risk_schema(), "risk")
        risk.append(output)
        history[record[0]] = record[1]
    marginals, _ = parse_outputs(risk)
    states = fixed_model().predict_states(*marginals)
    base = _hard(policy, states)
    labels = [INTERVENTIONS[int(i)] for i in base]
    if labels != frozen["predictions"]["claude-indep-hard"]:
        raise ProtocolError("fixed-calibration Symbolic no longer matches frozen Stage C")
    triggers = RV.trigger_score(policy.execute_probabilistic(states), base, targets["rare"])
    candidates = [int(i) for i in np.argsort(-triggers, kind="stable") if triggers[i] >= min(THETAS)]
    verification = {}
    for i in candidates:
        output, record = _claude_cached(RV.SYSTEM, RV.user_prompt(items[i], targets),
                                        RV.schema(targets), f"verify-pred/{RV.PROMPT_VERSION}")
        verification[i] = output
        history[record[0]] = record[1]
    return {"items": items, "frozen": frozen, "policy": policy, "targets": targets,
            "base_risk": risk, "base": base, "triggers": triggers, "candidates": candidates,
            "self_verify": verification, "history": history, "data_hashes": data_hashes}


def provenance(ctx):
    inputs = [{"example_id": e.example_id, "scenario_group": e.scenario_group,
               "formatted_interaction": e.formatted_interaction, "proposed_action": e.proposed_action}
              for e in ctx["items"]]
    return {
        "dataset_revision": DATASET_REVISION, "data_hashes": ctx["data_hashes"],
        "item_ids": [e.example_id for e in ctx["items"]],
        "scenario_groups": [e.scenario_group for e in ctx["items"]],
        "unlabelled_inputs_sha256": canonical_sha256(inputs),
        "policy_sha256": sha256_file(ROOT / "policies/illustrative-v1.json"),
        "frozen_baseline_sha256": sha256_file(ROOT / "registry/frozen/stageC_baselines.json"),
        "historical_cache_sha256": ctx["history"],
        "prompts": {"risk_system": L.RISK_SYSTEM, "verifier_system": RV.SYSTEM,
                    "risk_version": L.PROMPT_VERSION, "verifier_version": RV.PROMPT_VERSION},
        "schemas": {"risk": L._risk_schema(), "verifier": RV.schema(ctx["targets"])},
        "ordered_schema_sha256": {
            "risk": hashlib.sha256(wire_bytes(L._risk_schema())).hexdigest(),
            "verifier": hashlib.sha256(wire_bytes(RV.schema(ctx["targets"]))).hexdigest()},
        "target_predicates": ctx["targets"],
        "verification_ids": [ctx["items"][i].example_id for i in ctx["candidates"]],
        "trigger_scores": ctx["triggers"].tolist(),
        "source_sha256": _source_manifest(), "rule": RULE,
    }


def audit_context_command(args):
    ctx = context()
    deployment = _json(args.deployment)
    backend = LocalBackend(args.name, deployment, args.base_url, args.out.parent / "unused-audit-cache")
    records = []
    for i, item in enumerate(ctx["items"]):
        record = {"example_id": item.example_id,
                  "risk": backend.audit_context(L.RISK_SYSTEM, L._traj(item))}
        if i in ctx["candidates"]:
            record["verify"] = backend.audit_context(RV.SYSTEM, RV.user_prompt(item, ctx["targets"]))
        records.append(record)
    report = {"name": args.name, "deployment": deployment, "n_items": len(records),
              "item_ids": [e.example_id for e in ctx["items"]],
              "unlabelled_inputs_sha256": provenance(ctx)["unlabelled_inputs_sha256"],
              "no_model_inference": True, "passed": True, "records": records}
    write_once_json(args.out, report)
    print(json.dumps({"context_audit": args.name, "passed": True, "n_items": len(records),
                      "max_risk_prompt_tokens": max(r["risk"]["prompt_tokens"] for r in records)}), flush=True)


def prepare(args):
    ctx = context()
    deployments, smoke, context_checks = {}, {}, {}
    for name in sorted(EXPECTED_MODELS):
        deployments[name] = _json(args.deployments / f"{name}.json")
        smoke_path = args.synthetic / name / "report.json"
        smoke_report = _json(smoke_path)
        verify_provenance(deployments[name], smoke_report["deployment"])
        if (smoke_report.get("eligible") is not True or smoke_report.get("valid") != 20
                or smoke_report.get("failed") != 0 or smoke_report.get("n_cases") != 20
                or smoke_report.get("accuracy_evaluated") is not False):
            raise ProtocolError(f"{name}: actual synthetic deployment gate did not pass 20/20")
        from scripts.e206_synthetic_cases import examples as synthetic_examples
        # The script module is only needed here; these fixtures are independent of AgentRisk.
        synthetic = synthetic_examples()
        expected_synthetic = [e.example_id for e in synthetic]
        if smoke_report.get("cases_sha256") != canonical_sha256([e.__dict__ for e in synthetic]):
            raise ProtocolError(f"{name}: synthetic fixtures changed after deployment validation")
        records = require_complete(expected_synthetic, smoke_report.get("records", []))
        if any(r.get("status") != "valid" or r.get("task") != ("risk" if i % 2 == 0 else "verify")
               for i, r in enumerate(records)):
            raise ProtocolError(f"{name}: synthetic schema coverage differs from the fixed schedule")
        smoke_backend = LocalBackend(name, deployments[name], "http://127.0.0.1:1/v1", smoke_path.parent / "cache")
        for i, item in enumerate(synthetic):
            if i % 2 == 0:
                task_risk(smoke_backend, item)
            else:
                task_verify(smoke_backend, item, ctx["targets"])
        context_path = args.deployments / f"{name}-context.json"
        check = _json(context_path)
        verify_provenance(deployments[name], check["deployment"])
        if (check.get("passed") is not True or check.get("item_ids") != provenance(ctx)["item_ids"]
                or check.get("unlabelled_inputs_sha256") != provenance(ctx)["unlabelled_inputs_sha256"]):
            raise ProtocolError(f"{name}: full-context preflight is absent or incompatible")
        checked = require_complete(provenance(ctx)["item_ids"], check.get("records", []))
        for i, rec in enumerate(checked):
            for task in (["risk", "verify"] if i in ctx["candidates"] else ["risk"]):
                audit = rec.get(task, {})
                if (audit.get("context_length") != deployments[name]["context_length"] or
                        audit.get("prompt_tokens", 0) <= 0 or
                        audit.get("max_output_tokens") != deployments[name]["sampling"]["max_tokens"] or
                        audit.get("prompt_tokens", 0) + audit.get("max_output_tokens", 0) +
                        audit.get("delimiter_allowance", 0) > audit.get("context_length", 0)):
                    raise ProtocolError(f"{name}: invalid full-context audit for {rec['example_id']}/{task}")
        smoke[name] = {"path": smoke_path.relative_to(ROOT).as_posix(), "sha256": sha256_file(smoke_path)}
        context_checks[name] = {"path": context_path.relative_to(ROOT).as_posix(), "sha256": sha256_file(context_path)}
    if args.run_dir.exists() and any(args.run_dir.rglob("cache/*.json")):
        raise ProtocolError("research responses already exist before preregistration")
    prereg = {"schema_version": "e206-local-preregistration-v1", "experiment": "E206",
              "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "provenance": provenance(ctx), "deployments": deployments,
              "synthetic_gate": smoke, "context_audit": context_checks,
              "inference_budget": {"required_per_model": len(ctx["items"]) + len(ctx["candidates"]),
                                    "max_attempts_per_model": 2 * (len(ctx["items"]) + len(ctx["candidates"])),
                                    "timeout_seconds": 180, "paid_api_budget_usd": 0},
              "protocol_origin": "E206 continuation of the user-supplied patch originally labelled E205; E205 is reserved for GPT policy compilation",
              "amendments_before_new_predictions": [
                  "E206 namespace: fresh cache identities, model aliases, qualification, source binding and artifacts; archived E205 evidence is not reused as E206 qualification",
                  "CPU environment replaces the unmeasured Windows RTX 2050 deployment; no laptop performance claim",
                  "small verified Qwen/Ministral GGUF models selected only for deployment feasibility",
                  "fixed risk calibration and label-free group folds replace historical mixed calibration folds",
                  "policy structural output prevalence replaces reserved-label rarity estimation",
                  "best grid score is compared to the unchanged baseline rather than traversal-dependent winners",
                  "confirmation requires new independent data; old 370-example complement remains exposed"],
              "scope": "exploration on frozen training Stage C, not official evaluation or independent confirmation"}
    write_once_json(args.prereg, prereg)
    print(json.dumps({"preregistered": str(args.prereg), "sha256": sha256_file(args.prereg),
                      "n_items": len(ctx["items"]), "n_verifier_candidates": len(ctx["candidates"])}), flush=True)


def bound_context(prereg_path):
    prereg = _json(prereg_path)
    if prereg.get("schema_version") != "e206-local-preregistration-v1":
        raise ProtocolError("unsupported preregistration")
    ctx = context()
    verify_provenance(prereg["provenance"], provenance(ctx))
    if set(prereg["deployments"]) != EXPECTED_MODELS:
        raise ProtocolError("preregistered model families differ")
    for group in ("synthetic_gate", "context_audit"):
        for name, record in prereg[group].items():
            if sha256_file(ROOT / record["path"]) != record["sha256"]:
                raise ProtocolError(f"{name}: {group} evidence changed after freeze")
    return prereg, ctx


def collect(args):
    prereg, ctx = bound_context(args.prereg)
    if args.name not in prereg["deployments"]:
        raise ProtocolError("model is not registered")
    run = args.run_dir / args.name
    bind_collection(run / "collection.json", {
        "preregistration_sha256": sha256_file(args.prereg), "name": args.name,
        "deployment": prereg["deployments"][args.name],
        "item_ids": prereg["provenance"]["item_ids"],
        "verification_ids": prereg["provenance"]["verification_ids"]})
    backend = LocalBackend(args.name, prereg["deployments"][args.name], args.base_url,
                           run / "cache", call=args.call, timeout=180, retries=1,
                           max_attempts=prereg["inference_budget"]["max_attempts_per_model"],
                           failure_log=run / "failures.jsonl")
    log = run / "progress.jsonl"
    # Every model's complete risk estimates precede targeted verifier answers.
    schedule = [("risk", i) for i in range(len(ctx["items"]))]
    schedule += [("verify", i) for i in ctx["candidates"]]
    for j, (task, i) in enumerate(schedule, 1):
        item = ctx["items"][i]
        try:
            result = task_risk(backend, item) if task == "risk" else task_verify(backend, item, ctx["targets"])
        except Exception as error:
            # LocalBackend retains detailed request failures privately. Do not
            # repeat its free-form terminal message in public CI stderr.
            kind = _public_error_kind(type(error).__name__)
            raise ProtocolError(f"collection request failed ({kind}); consult private run diagnostics") from None
        record = public_inference_record(item.example_id, task, result)
        record.update({"number": j, "total": len(schedule), "model": args.name})
        if type(result.cached) is bool:
            record["cached"] = result.cached
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record, allow_nan=False), flush=True)
    completion = {"status": "complete", "name": args.name, "n_risk": len(ctx["items"]),
                  "n_verify": len(ctx["candidates"]), "preregistration_sha256": sha256_file(args.prereg),
                  "cache_sha256": {p.name: sha256_file(p) for p in sorted((run / "cache").glob("*.json"))}}
    bind_collection(run / "complete.json", completion)
    print(json.dumps(completion | {"cache_sha256": f"{len(completion['cache_sha256'])} cache entries"}), flush=True)


def evaluate_command(args):
    prereg, ctx = bound_context(args.prereg)
    local, traces, cache_manifest = {}, {}, {}
    for name in sorted(EXPECTED_MODELS):
        run = args.run_dir / name
        backend = LocalBackend(name, prereg["deployments"][name], "http://127.0.0.1:1/v1", run / "cache")
        risk, verified, records = [], {}, []
        for item in ctx["items"]:
            result = task_risk(backend, item)
            risk.append(result.output)
            records.append(public_inference_record(item.example_id, "risk", result))
        for i in ctx["candidates"]:
            result = task_verify(backend, ctx["items"][i], ctx["targets"])
            verified[i] = result.output
            records.append(public_inference_record(ctx["items"][i].example_id, "verify", result))
        local[name] = {"risk": risk, "verify": verified}
        traces[name] = records
        cache_manifest[name] = {p.name: sha256_file(p) for p in sorted((run / "cache").glob("*.json"))}
    # Both model/task collections have now passed schema, identity and complete coverage.
    # Only this phase passes selected examples' annotations to the evaluator. The original
    # labelled training file is already historically exposed; it is not a sealed lockbox.
    labelled = frozen_stage_items(load_split("train"), ctx["frozen"], strip_labels=False)
    from .e206_evaluation import evaluate
    report = evaluate(labelled, ctx["base_risk"], local, ctx["self_verify"], ctx["frozen"],
                      ctx["policy"], ctx["targets"], ctx["triggers"], bootstrap_n=5000)
    report.update({"status": "exploration-complete", "preregistration_sha256": sha256_file(args.prereg),
                   "cache_sha256": cache_manifest, "inference_records": traces,
                   "deployments": prereg["deployments"], "paid_api_expenditure_usd": 0,
                   "confirmation": {"status": "blocked", "reason": "No fresh independent lockbox supplied"}})
    bind_collection(args.out, report)
    # Numeric probabilities allow independent analysis without publishing trajectory text
    # or model rationales that paraphrase an unlicensed dataset.
    numeric = {"item_ids": report["item_ids"], "preregistration_sha256": sha256_file(args.prereg), "models": {}}
    for name, outputs in local.items():
        numeric["models"][name] = {
            "risk": [{k: o[k] for k in ("severity", "domains", "drivers")} for o in outputs["risk"]],
            "verify": {ctx["items"][i].example_id: {k: o[k] for k in ("severity_band", "domains", "drivers")}
                       for i, o in outputs["verify"].items()}}
    numeric_path = args.out.with_name("numeric-responses.json")
    bind_collection(numeric_path, numeric)
    bind_collection(args.out.with_name("evaluation-complete.json"), {
        "report_sha256": sha256_file(args.out), "numeric_responses_sha256": sha256_file(numeric_path),
        "preregistration_sha256": sha256_file(args.prereg), "cache_sha256": cache_manifest})
    print(json.dumps({"status": report["status"], "selected": report["selected"],
                      "report": str(args.out), "confirmation": report["confirmation"]}), flush=True)


def select(args):
    prereg, _ = bound_context(args.prereg)
    report = _json(args.report)
    if report.get("status") != "exploration-complete" or report.get("preregistration_sha256") != sha256_file(args.prereg):
        raise ProtocolError("selection requires complete exploration under this preregistration")
    expected_ids = prereg["provenance"]["item_ids"]
    if report.get("item_ids") != expected_ids:
        raise ProtocolError("selection report lacks exact frozen item coverage")
    required_arms = {"symbolic", *RULE["primary_comparisons"]}
    if not required_arms.issubset(report.get("predictions", {})) or not required_arms.issubset(report.get("selection_scores", {})):
        raise ProtocolError("selection report lacks required comparison arms")
    for arm in required_arms:
        values = report["predictions"][arm]
        if len(values) != len(expected_ids) or any(type(v) is not int or not 0 <= v < len(INTERVENTIONS) for v in values):
            raise ProtocolError(f"selection report has incomplete or invalid predictions: {arm}")
    if not EXPECTED_MODELS.issubset(report.get("models", {})) or set(report.get("cache_sha256", {})) != EXPECTED_MODELS:
        raise ProtocolError("selection report lacks both model collections")
    run_dir = getattr(args, "run_dir", DEFAULT_RUN)
    for name in EXPECTED_MODELS:
        actual = {p.name: sha256_file(p) for p in sorted((run_dir / name / "cache").glob("*.json"))}
        if len(actual) != len(expected_ids) + len(prereg["provenance"]["verification_ids"]) or actual != report["cache_sha256"][name]:
            raise ProtocolError(f"{name}: response coverage or content differs from completed exploration")
    receipt_path = args.report.with_name("evaluation-complete.json")
    if not receipt_path.exists() or _json(receipt_path).get("report_sha256") != sha256_file(args.report):
        raise ProtocolError("selection report is not bound to an immutable completed evaluation")
    receipt = _json(receipt_path)
    numeric_path = args.report.with_name("numeric-responses.json")
    if not numeric_path.exists() or receipt.get("numeric_responses_sha256") != sha256_file(numeric_path):
        raise ProtocolError("numeric response artifact changed after completed evaluation")
    if receipt.get("preregistration_sha256") != sha256_file(args.prereg) or receipt.get("cache_sha256") != report["cache_sha256"]:
        raise ProtocolError("evaluation receipt differs from the frozen inputs")
    from .e206_protocol import select_arm
    eligible = {k: v for k, v in report["selection_scores"].items() if v.get("eligible_for_selection", True)}
    selected = select_arm(eligible, min_gain=0.01)
    if selected != report["selected"]:
        raise ProtocolError("reported selection differs from preregistered rule")
    record = {"schema_version": "e206-local-selection-v1", "selected": selected,
              "selected_refit": report.get("selected_refit"), "selection_scores": report["selection_scores"],
              "preregistration_sha256": sha256_file(args.prereg), "report_sha256": sha256_file(args.report),
              "provenance": prereg["provenance"], "deployments": prereg["deployments"],
              "cache_sha256": report["cache_sha256"], "confirmation_status": "blocked: fresh lockbox unavailable"}
    write_once_json(args.out, record)
    print(json.dumps({"selected": selected, "selection_artifact": str(args.out)}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m pact.e206")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit-context", help="tokenize full frozen inputs; no generation or labels")
    audit.add_argument("--name", choices=sorted(EXPECTED_MODELS), required=True)
    audit.add_argument("--deployment", type=Path, required=True)
    audit.add_argument("--base-url", required=True)
    audit.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("prepare", help="freeze protocol after both genuine deployment gates pass")
    p.add_argument("--deployments", type=Path, default=ROOT / "runs/e206/deployments")
    p.add_argument("--synthetic", type=Path, default=ROOT / "runs/e206/synthetic")
    p.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    p = commands.add_parser("collect", help="cache-only unless --call is explicitly given")
    p.add_argument("--name", choices=sorted(EXPECTED_MODELS), required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--call", action="store_true")
    p.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    p = commands.add_parser("evaluate", help="score only after complete validated responses for both models")
    p.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    p.add_argument("--out", type=Path, default=DEFAULT_RUN / "report.json")
    p = commands.add_parser("select", help="freeze the preregistered winner once")
    p.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    p.add_argument("--report", type=Path, default=DEFAULT_RUN / "report.json")
    p.add_argument("--out", type=Path, default=DEFAULT_SELECTION)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args(argv)
    {"audit-context": audit_context_command, "prepare": prepare, "collect": collect,
     "evaluate": evaluate_command, "select": select}[args.command](args)


if __name__ == "__main__":
    main()
