"""E202: prospectively bound GPT comparison on frozen Stage C inputs.

Preparation is label independent. Imported/collected records must cover every
declared model and task before the shared corrected evaluator consults labels.
The pinned training file already contains annotations; context construction
strips those fields before constructing requests, rather than promising that
the underlying file has never been opened.
No alternative model family, synthetic runner or paid backend is eligible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from . import e206 as foundation
from . import e206_evaluation as evaluation
from .backends import get_backend, risk_request, verifier_request
from .codex_backend import validate_and_normalize, validate_deployment
from .data import ROOT, load_split
from .e206_protocol import ProtocolError, canonical_sha256, sha256_file, write_once_json
from .local_backend import strict_json
from .protocol_integrity import dataset_identity

PLAN_FORMAT = "pact-e202-plan-v1"
BUNDLE_FORMAT = "pact-gpt-responses-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def request_sha(request):
    # Same semantic request hash as E204; the backend additionally pins wire order.
    return canonical_sha256(list(request))


def source_identity():
    return canonical_sha256({p.relative_to(ROOT).as_posix(): sha256_file(p)
                             for p in sorted((ROOT / "src/pact").rglob("*.py"))})


def schedule(ctx):
    for item in ctx["items"]:
        yield "risk", item, risk_request(item)
    for index in ctx["candidates"]:
        item = ctx["items"][index]
        yield "verify", item, verifier_request(item, ctx["targets"])


def make_plan(ctx=None):
    """Create a draft request inventory. A draft is not a model preregistration."""
    ctx = foundation.context() if ctx is None else ctx
    return {
        "format": PLAN_FORMAT, "experiment": "E202", "status": "draft-unbound",
        "split": "train:frozen-stage-c", "models": {},
        "item_manifest": [[e.example_id, e.scenario_group] for e in ctx["items"]],
        "dataset_sha256": ctx["data_hashes"], "source_sha256": source_identity(),
        "policy_sha256": sha256_file(ROOT / "policies/illustrative-v1.json"),
        "stage_c_sha256": sha256_file(ROOT / "registry/frozen/stageC_baselines.json"),
        "historical_responses": ctx["history"], "targets": ctx["targets"],
        "candidate_indices": ctx["candidates"], "trigger_scores": ctx["triggers"].tolist(),
        "requests": [{"task": task, "example_id": item.example_id, "request_sha256": request_sha(req)}
                     for task, item, req in schedule(ctx)],
        "rule": {
            "risk_calibration": {"lambda": 0, "tau": 1, "fit_coupling": False},
            "folds": 5, "fold_seeds": [7, 11, 13], "min_inner_gain": .005,
            "min_arm_gain": .01, "theta": [.02, .05, .10, .20, .35, .50], "alpha": [.5, 1.],
            "bootstrap": {"resamples": 5000, "seed": 2027, "unit": "paired scenario groups"},
            "arms": ["standalone", "claude-anchor-gpt-verification", "equal-weight-average"],
            "parser": "E201 explicit categorical normalization, then historical parse_outputs smoothing",
            "selection": "fold-local verifier tuning; mean OOF score; minimum +.01; fewer calls; arm name",
            "missing_response": "reject all comparisons until every declared model is complete",
            "confirmation": "pending fresh lockbox; Stage C scores are exploratory only",
            "same_model_control": "archived Claude responses; excluded from candidate selection",
            "reverse_anchor": "not registered; GPT-anchor Claude verification is not executed",
        },
        "logical_requests_per_model": len(ctx["items"]) + len(ctx["candidates"]),
        "requested_model_labels": ["GPT-6 Astra", "GPT-6 Sol"],
        "exact_model_ids": "unverified; no aliases silently substituted",
    }


def _catalog_receipt(catalog):
    """Keep only the public identity/eligibility portion of an access audit."""
    fields = ("authentication", "catalog_complete", "quota_state", "cli_version", "cli_sha256", "catalog_sha256")
    if not isinstance(catalog, dict) or not isinstance(catalog.get("models"), list):
        raise ProtocolError("A complete observed catalog receipt is required")
    receipt = {key: catalog.get(key) for key in fields}
    models = []
    for row in catalog["models"]:
        if not isinstance(row, dict) or not isinstance(row.get("model"), str) or not row["model"]:
            raise ProtocolError("Catalog entries need exact model identifiers")
        efforts = row.get("supportedReasoningEfforts")
        if not isinstance(efforts, list) or any(not isinstance(e, dict) or not isinstance(e.get("reasoningEffort"), str) for e in efforts):
            raise ProtocolError("Catalog reasoning-effort entries are invalid")
        models.append({"model": row["model"], "supportedReasoningEfforts": [
            {"reasoningEffort": effort["reasoningEffort"]} for effort in efforts]})
    if len({entry["model"] for entry in models}) != len(models):
        raise ProtocolError("Catalog has duplicate model identifiers")
    receipt["models"] = models
    return receipt


def _validate_model_catalog(identities, catalog):
    """Apply identical eligibility checks when binding and on every later use."""
    if not isinstance(identities, dict) or not identities:
        raise ProtocolError("At least one exact GPT deployment is required")
    if (catalog.get("authentication") != "chatgpt" or catalog.get("catalog_complete") is not True
            or catalog.get("quota_state") != "no_limit_reported"):
        raise ProtocolError("A successful current subscription catalog and quota audit is required")
    observed = {entry["model"]: entry for entry in catalog["models"]}
    for name, identity in identities.items():
        if (not isinstance(name, str) or not name or not isinstance(identity, dict)
                or identity.get("backend") != "codex-cli" or identity.get("simulated") is not False):
            raise ProtocolError("E202 requires non-simulated, subscription Codex identities")
        deployment = identity.get("deployment", {})
        model = deployment.get("model_id")
        validate_deployment(deployment, model)
        if identity.get("model") != model:
            raise ProtocolError("Displayed model identity differs from its exact deployment model")
        if model not in observed or not model.lower().startswith("gpt-"):
            raise ProtocolError("The exact GPT model is absent from the observed account catalog")
        if any(deployment.get(key) != catalog.get(key) for key in ("cli_version", "cli_sha256", "catalog_sha256")):
            raise ProtocolError("Deployment differs from the observed CLI/catalog")
        efforts = {v["reasoningEffort"] for v in observed[model].get("supportedReasoningEfforts", [])}
        if deployment["reasoning_effort"] not in efforts:
            raise ProtocolError("Reasoning effort is absent from the model catalog")
    if len({x["deployment"]["model_id"] for x in identities.values()}) != len(identities):
        raise ProtocolError("Duplicate exact model IDs cannot masquerade as independent models")


def bind_models(plan, identities, catalog):
    """Bind exact observed catalog IDs prospectively, before accepting outputs."""
    if plan.get("format") != PLAN_FORMAT or plan.get("status") != "draft-unbound":
        raise ProtocolError("A draft and at least one exact GPT deployment are required")
    receipt = _catalog_receipt(catalog)
    _validate_model_catalog(identities, receipt)
    return {**plan, "status": "preregistered", "models": identities,
            "catalog_receipt": receipt, "catalog_receipt_sha256": canonical_sha256(receipt)}


def verify_plan(plan, ctx):
    if plan.get("status") != "preregistered" or not plan.get("models"):
        raise ProtocolError("Unbound draft cannot collect, evaluate or select research arms")
    receipt = _catalog_receipt(plan.get("catalog_receipt"))
    if (receipt != plan["catalog_receipt"]
            or canonical_sha256(receipt) != plan.get("catalog_receipt_sha256")):
        raise ProtocolError("Stored model catalog receipt differs from its committed digest")
    _validate_model_catalog(plan["models"], receipt)
    expected = make_plan(ctx)
    for key, value in expected.items():
        if key in {"status", "models"}:
            continue
        if canonical_sha256(plan.get(key)) != canonical_sha256(value):
            raise ProtocolError(f"E202 plan provenance differs: {key}")


def collect(plan, ctx, backends):
    """Use cache-first backends. Persistent attempt budgets live in each backend.

    Real invocation still requires E201's production isolation qualification.
    The returned private bundles may contain rationale and must not be published.
    """
    verify_plan(plan, ctx)
    if set(backends) != set(plan["models"]):
        raise ProtocolError("Every preregistered model must be supplied")
    bundles = {}
    for name, backend in backends.items():
        if backend.model_identity() != plan["models"][name] or backend.simulated:
            raise ProtocolError("Collector model differs or is a synthetic runner")
        records = []
        for task, item, req in schedule(ctx):
            result = backend.complete_json(*req)
            if result.extra.get("simulated") is not False or result.backend != "codex-cli" or result.model != backend.model:
                raise ProtocolError("Response is simulated or has an incompatible model identity")
            output, _ = validate_and_normalize(result.output, req[2])
            records.append({"task": task, "example_id": item.example_id, "request_sha256": request_sha(req),
                            "response_sha256": canonical_sha256(output), "output": output,
                            "cache_sha256": sha256_file(backend.cache_path(*req)),
                            "accounting": {"seconds": result.secs, "input_tokens": result.input_tokens,
                                           "output_tokens": result.output_tokens}})
        bundles[name] = {"format": BUNDLE_FORMAT, "model_identity": plan["models"][name],
                         "plan_sha256": canonical_sha256(plan), "records": records}
    return bundles


def validate_bundles(plan, ctx, bundles):
    verify_plan(plan, ctx)
    if set(bundles) != set(plan["models"]):
        raise ProtocolError("All preregistered GPT model bundles are required")
    requests = {(task, item.example_id): req for task, item, req in schedule(ctx)}
    outputs, accounting = {}, {}
    for name, bundle in bundles.items():
        identity = plan["models"][name]
        if (identity.get("backend") != "codex-cli" or identity.get("simulated") is not False
                or bundle.get("format") != BUNDLE_FORMAT or bundle.get("model_identity") != identity
                or bundle.get("plan_sha256") != canonical_sha256(plan)):
            raise ProtocolError("Bundle model/protocol identity differs or is synthetic")
        records = bundle.get("records", [])
        by_key = {(r.get("task"), r.get("example_id")): r for r in records}
        if len(by_key) != len(records) or set(by_key) != set(requests):
            raise ProtocolError(f"{name}: complete unique response coverage is required")
        normalized = {}
        for key, req in requests.items():
            record = by_key[key]
            if (record.get("request_sha256") != request_sha(req)
                    or record.get("response_sha256") != canonical_sha256(record.get("output"))):
                raise ProtocolError("Response hash/request identity differs")
            if not isinstance(record.get("cache_sha256"), str) or not _SHA256.fullmatch(record["cache_sha256"]):
                raise ProtocolError("Every response requires a raw cache SHA-256 receipt")
            output, _ = validate_and_normalize(record["output"], req[2])
            normalized[key] = output
        outputs[name] = {
            "risk": [normalized["risk", e.example_id] for e in ctx["items"]],
            "verify": {i: normalized["verify", ctx["items"][i].example_id] for i in ctx["candidates"]},
        }
        # Whitelist numbers; imported prose never enters a public report.
        ordered_records = [by_key[key] for key in requests]
        accounting[name] = {"logical_responses": len(records), "source": "collector-declared",
                            "record_order": [{"task": task, "example_id": eid} for task, eid in requests],
                            "response_hashes": [r["response_sha256"] for r in ordered_records],
                            "raw_cache_hashes": [r["cache_sha256"] for r in ordered_records],
                            "attestation": "Hashes link supplied response and raw-cache bytes; imported bundles alone do not authenticate model generation."}
        for field in ("seconds", "input_tokens", "output_tokens"):
            values = [r.get("accounting", {}).get(field) for r in records]
            if all(type(v) in (int, float) and 0 <= v < float("inf") for v in values):
                accounting[name]["total_" + field] = sum(values)
    return outputs, accounting


def evaluate(plan, ctx, bundles):
    local, accounting = validate_bundles(plan, ctx, bundles)
    items = labelled_items(ctx)
    report = evaluation.evaluate(items, ctx["base_risk"], local, ctx["self_verify"],
                                 ctx["frozen"], ctx["policy"], ctx["targets"], ctx["triggers"],
                                 bootstrap_n=plan["rule"]["bootstrap"]["resamples"])
    return {**report, "experiment": "E202", "plan_sha256": canonical_sha256(plan),
            "inference_accounting": accounting, "models_frozen": plan["models"],
            "provenance_limit": "The independently committed plan and raw-cache archive are required to authenticate supplied calculations; internally consistent hashes alone are not proof of genuine inference."}


def labelled_items(ctx):
    """Return scoring annotations only after all prediction checks succeed.

    The collection context strips annotations after reading the pinned training
    file; this boundary concerns their use in scoring, not initial file access.
    """
    dataset_identity(ROOT)
    ids = [e.example_id for e in ctx["items"]]
    rows = load_split("train", item_ids=set(ids))
    by_id = {e.example_id: e for e in rows}
    if len(rows) != len(ids) or set(by_id) != set(ids):
        raise ProtocolError("Frozen exploration label coverage differs")
    ordered = [by_id[i] for i in ids]
    if [e.scenario_group for e in ordered] != [e.scenario_group for e in ctx["items"]]:
        raise ProtocolError("Frozen exploration group membership differs")
    return ordered


def _load(path):
    return strict_json(Path(path).read_text(encoding="utf-8"))


def publish_bundles(directory, bundles):
    """Resume complete private exports without overwriting an existing record."""
    directory = Path(directory)
    destinations = [(directory / (canonical_sha256(name) + ".json"), bundle)
                    for name, bundle in bundles.items()]

    def matches(path, bundle):
        if canonical_sha256(_load(path)) != canonical_sha256(bundle):
            raise ProtocolError("Existing private response bundle differs; it cannot be overwritten")

    # Reject existing drift before writing any other model's missing bundle.
    for path, bundle in destinations:
        if path.exists():
            matches(path, bundle)
    for path, bundle in destinations:
        if path.exists():
            matches(path, bundle)
            continue
        try:
            write_once_json(path, bundle)
        except FileExistsError:
            # Another identical export may have won the atomic publication race.
            matches(path, bundle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    draft = sub.add_parser("plan")
    draft.add_argument("--out", type=Path, required=True)
    bind = sub.add_parser("preregister")
    bind.add_argument("--plan", type=Path, required=True)
    bind.add_argument("--identities", type=Path, required=True)
    bind.add_argument("--catalog", type=Path, required=True)
    bind.add_argument("--out", type=Path, required=True)
    col = sub.add_parser("collect")
    col.add_argument("--plan", type=Path, required=True)
    col.add_argument("--out", type=Path, required=True, help="private bundle directory")
    col.add_argument("--call", action="store_true")
    col.add_argument("--max-attempts", type=int, default=0)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--plan", type=Path, required=True)
    ev.add_argument("--bundles", type=Path, required=True)
    ev.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        write_once_json(args.out, make_plan())
    elif args.command == "preregister":
        plan = _load(args.plan)
        if canonical_sha256(plan) != canonical_sha256(make_plan()):
            raise ProtocolError("Draft provenance changed before preregistration")
        write_once_json(args.out, bind_models(plan, _load(args.identities), _load(args.catalog)))
    elif args.command == "collect":
        plan, ctx = _load(args.plan), foundation.context()
        verify_plan(plan, ctx)
        if args.max_attempts < 0 or (args.call and args.max_attempts <= 0):
            raise ProtocolError("Live collection requires a positive bounded attempt budget")
        backends = {name: get_backend(name, call=args.call, max_attempts=args.max_attempts)
                    for name in plan["models"]}
        bundles = collect(plan, ctx, backends)
        publish_bundles(args.out, bundles)
    else:
        plan, ctx = _load(args.plan), foundation.context()
        bundles = {name: _load(args.bundles / (canonical_sha256(name) + ".json")) for name in plan["models"]}
        write_once_json(args.out, evaluate(plan, ctx, bundles))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
