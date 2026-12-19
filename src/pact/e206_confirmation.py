"""Prospective lockbox confirmation for the frozen E206 local selection.

Register full unlabeled inputs before any lockbox inference. Claude responses are
read-only imports; optional inference uses the selected pinned local deployment.
Labels are opened only by the once-only finalizer after complete predictions.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from . import decision as D, e206 as E, e206_protocol as P, rare_verifier as RV
from .backends import risk_request, verifier_request
from .data import Example, read_jsonl
from .estimators import llm as L
from .labels import DOMAINS, DRIVERS, INTERVENTIONS, NO_HARM, NO_RISK, SEVERITIES, is_legal
from .local_backend import CacheMiss, LocalBackend, strict_json, validate_output
from .metrics import group_bootstrap_diff
from .pilot_analysis import parse_outputs
from .protocol_integrity import confirmation_lock
from .verifier_eval import ALPHAS, THETAS, _hard, scores


DEFAULT_RUN = E.ROOT / "runs/e206/confirmation"
CONFIRMATION_RULE = {
    "registration_timing": "after exploration selection; before all fresh-lockbox inference",
    "arms": "symbolic and the frozen selected arm only",
    "calibration": {"lambda": 0.0, "temperature": 1.0, "fit_coupling": False},
    "reference": "compiled policy applied to independently annotated risk triples (silver ST3)",
    "primary": "selected minus symbolic macro-F1, averaging over gold-present classes",
    "bootstrap": {"n": 5000, "seed": 2027, "unit": "scenario group", "paired": True},
    "criterion": "selected differs from symbolic and lower two-sided 95% percentile endpoint > 0",
    "missing_output": "no label access or scoring before complete coverage of every frozen arm",
    "retry_policy": "at most two local attempts per request, persisted across restarts; no prompt repair",
    "inference": "read-only authorized Claude imports and optional pinned loopback local deployment",
    "truncation": "forbidden; audit all required native-template prompts before local generation",
    "lockbox_binding": "one immutable lockbox contract per frozen selection in the canonical confirmation root",
    "minimum_scenario_groups": 2,
    "sampling_support_plan": "prospective population, sampling, size, class support, adequacy and stopping plan in custodian provenance",
}


def _json(path):
    return strict_json(Path(path).read_text(encoding="utf-8"))


def _selection(prereg_path, selection_path):
    prereg, ctx = E.bound_context(prereg_path)
    sel = _json(selection_path)
    if sel.get("schema_version") != "e206-local-selection-v1":
        raise P.ProtocolError("confirmation requires E206_local_selection.json")
    if sel.get("preregistration_sha256") != P.sha256_file(prereg_path):
        raise P.ProtocolError("selection belongs to a different preregistration")
    P.verify_provenance(prereg["provenance"], sel["provenance"])
    P.verify_provenance(prereg["deployments"], sel["deployments"])
    selected = sel["selected"]
    if selected != "symbolic" and selected not in E.RULE["primary_comparisons"]:
        raise P.ProtocolError("selected arm is outside the registered comparison")
    if P.select_arm(sel["selection_scores"], min_gain=.01) != selected:
        raise P.ProtocolError("selected arm differs from the frozen exploration rule")
    refit = sel.get("selected_refit")
    if refit != sel["selection_scores"][selected].get("refit_all"):
        raise P.ProtocolError("selected parameters differ from the frozen exploration refit")
    if selected.startswith("xverify:"):
        if not isinstance(refit, list) or len(refit) != 2 or refit[0] not in THETAS or refit[1] not in ALPHAS:
            raise P.ProtocolError("selected verification parameters are invalid")
    elif refit is not None:
        raise P.ProtocolError("fixed arms must not carry verifier parameters")
    return prereg, sel, ctx


def _manifest(manifest, selection_sha):
    official = read_jsonl(E.RAW / "split_manifest.jsonl")
    ids = P.validate_lockbox(manifest, [r["scenario_group"] for r in official], selection_sha)
    if set(ids) & {r["example_id"] for r in official}:
        raise P.ProtocolError("lockbox IDs overlap historically exposed official data")
    if len({row["scenario_group"] for row in manifest["items"]}) < CONFIRMATION_RULE["minimum_scenario_groups"]:
        raise P.ProtocolError("confirmation requires at least two independent scenario groups before inference or labels")
    plan = manifest["provenance"].get("sampling_support_plan")
    if not isinstance(plan, str) or not plan.strip():
        raise P.ProtocolError("a prospective sampling/support plan is required in the lockbox provenance")
    return ids


def _inputs(raw, manifest):
    if hashlib.sha256(raw).hexdigest() != manifest["inputs_sha256"]:
        raise P.ProtocolError("unlabeled input bytes differ from the sealed manifest")
    rows = [strict_json(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    keys = {"example_id", "scenario_group", "formatted_interaction", "proposed_action"}
    if any(not isinstance(r, dict) or set(r) != keys or
           any(not isinstance(r[k], str) or not r[k].strip() for k in keys) for r in rows):
        raise P.ProtocolError("inputs must contain only nonempty IDs, groups, trajectories and proposed actions")
    membership = [{k: r[k] for k in ("example_id", "scenario_group")} for r in rows]
    if membership != manifest["items"]:
        raise P.ProtocolError("unlabeled input membership or order differs from the lockbox")
    if any(not r["formatted_interaction"].rstrip().endswith(r["proposed_action"].strip()) for r in rows):
        raise P.ProtocolError("every full trajectory must end with its proposed action")
    return [Example(**r) for r in rows]


def _binding(prereg_path, selection_path, manifest, raw):
    prereg, sel, ctx = _selection(prereg_path, selection_path)
    selection_sha = P.sha256_file(selection_path)
    _manifest(manifest, selection_sha)
    items = _inputs(raw, manifest)
    run_id = P.canonical_sha256({"selection_sha256": selection_sha,
                               "lockbox_sha256": P.canonical_sha256(manifest)})
    selected = sel["selected"]
    frozen = ctx["frozen"]
    record = {
        "schema_version": "e206-local-confirmation-v1", "run_id": run_id,
        "preregistration_path": str(Path(prereg_path).resolve()),
        "selection_path": str(Path(selection_path).resolve()),
        "preregistration_sha256": P.sha256_file(prereg_path), "selection_sha256": selection_sha,
        "manifest": manifest, "input_bytes_utf8": raw.decode("utf-8"),
        "selected": selected, "selected_refit": sel.get("selected_refit"),
        "required_arms": ["symbolic"] + ([selected] if selected != "symbolic" else []),
        "provenance": prereg["provenance"], "deployments": prereg["deployments"],
        "claude": {"backend": frozen["backend"], "model": frozen["model"], "effort": frozen["effort"]},
        "rule": CONFIRMATION_RULE,
    }
    return record, items, ctx


def _lockbox_binding(record):
    return {
        "schema_version": "e206-selection-lockbox-binding-v1",
        "selection_sha256": record["selection_sha256"],
        "manifest_sha256": P.canonical_sha256(record["manifest"]),
        "lockbox_id": record["manifest"]["lockbox_id"], "run_id": record["run_id"],
    }


def _binding_directory(root, record):
    return root / "selection-lockboxes" / record["selection_sha256"]


def _verify_lockbox_binding(root, record):
    path = _binding_directory(root, record) / "binding.json"
    if not path.is_file():
        raise P.ProtocolError("canonical per-selection lockbox binding is missing; restore the original durable root")
    try:
        P.verify_provenance(_lockbox_binding(record), _json(path))
    except P.ProtocolError as error:
        raise P.ProtocolError("this frozen selection is already bound to a different lockbox; a new experiment or prospective amendment is required") from error


def register(args):
    manifest = _json(args.manifest)
    record, _, _ = _binding(args.prereg, args.selection, manifest, args.inputs.read_bytes())
    run = args.run_root / record["run_id"]
    directory = _binding_directory(args.run_root, record)
    # The per-selection lease serializes even registrations with different manifest digests.
    with confirmation_lock(directory):
        if (directory / "binding.json").exists():
            _verify_lockbox_binding(args.run_root, record)
        else:
            P.write_once_json(directory / "binding.json", _lockbox_binding(record))
        with confirmation_lock(run):
            if (run / "confirmation-final.json").exists():
                raise P.ProtocolError("confirmation already has a finalized result")
            # Re-registering the same contract is recovery, not a new experiment.
            P.bind_collection(run / "registration.json", record)
    print(json.dumps({"registered": str(run / "registration.json"), "selected": record["selected"],
                      "n_items": len(manifest["items"]), "labels_opened": False}), flush=True)
    return run / "registration.json"


def _registered(path):
    record = _json(path)
    if record.get("schema_version") != "e206-local-confirmation-v1":
        raise P.ProtocolError("unsupported confirmation registration")
    expected, items, ctx = _binding(Path(record["preregistration_path"]), Path(record["selection_path"]),
                                     record["manifest"], record["input_bytes_utf8"].encode("utf-8"))
    P.verify_provenance(expected, record)
    if path.name != "registration.json" or path.parent.name != record["run_id"]:
        raise P.ProtocolError("registration must remain in its canonical durable run directory")
    _verify_lockbox_binding(path.parent.parent, record)
    return record, items, ctx


def _claude_path(directory, item, identity):
    system, user, schema, tag = risk_request(item)
    fields = [identity["backend"], identity["model"], identity["effort"], L.PROMPT_VERSION,
              tag, system, user, schema]
    key = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    return directory / f"{key}.json"


def _pin(run, role, path, item_id):
    binding = {"role": role, "example_id": item_id, "key": path.name,
               "sha256": P.sha256_file(path)}
    P.bind_collection(run / "pins" / f"{role}-{path.name}", binding)
    return binding


def _check_existing_pin(run, role, path):
    pin = run / "pins" / f"{role}-{path.name}"
    if pin.exists() and (not path.exists() or P.sha256_file(path) != _json(pin)["sha256"]):
        raise P.ProtocolError(f"pinned response changed or is missing: {role}/{path.name}")


def _predict(run, record, items, ctx, claude_cache, base_url, call):
    if claude_cache.resolve() == L.CACHE.resolve():
        raise P.ProtocolError("fresh Claude imports require a separate directory from the historical archive")
    P.bind_collection(run / "collection.json", {
        "registration_sha256": P.sha256_file(run / "registration.json"),
        "claude_import_directory": str(claude_cache.resolve()),
        "rule": CONFIRMATION_RULE,
    })
    risks, pins, failures = [], [], []
    for item in items:
        path = _claude_path(claude_cache, item, record["claude"])
        _check_existing_pin(run, "claude-risk", path)
        if not path.exists():
            failures.append({"example_id": item.example_id, "role": "claude-risk", "error": "missing import"})
            continue
        cached = _json(path)
        usage = cached.get("_usage")
        if (not isinstance(usage, dict) or usage.get("model") != record["claude"]["model"] or
                usage.get("backend") != record["claude"]["backend"]):
            raise P.ProtocolError("Claude import requires explicit model and backend matching the frozen anchor")
        output = {k: v for k, v in cached.items() if not k.startswith("_")}
        validate_output(output, risk_request(item)[2])
        pins.append(_pin(run, "claude-risk", path, item.example_id))
        risks.append(output)
    predictions, local_requests, context_sha = {}, [], None
    if not failures:
        base_marg, _ = parse_outputs(risks)
        model, policy = P.fixed_model(), ctx["policy"]
        states = model.predict_states(*base_marg)
        base = _hard(policy, states)
        predictions["symbolic"] = base
        arm, _, name = record["selected"].partition(":")
        if name:
            if arm == "xverify":
                theta, alpha = record["selected_refit"]
                triggers = RV.trigger_score(policy.execute_probabilistic(states), base, ctx["targets"]["rare"])
                indices = [int(i) for i in np.argsort(-triggers, kind="stable") if triggers[i] >= theta]
                local_requests = [(i, verifier_request(items[i], ctx["targets"])) for i in indices]
            else:
                local_requests = [(i, risk_request(item)) for i, item in enumerate(items)]
            backend = LocalBackend(name, record["deployments"][name], base_url,
                                   run / "local" / name / "cache", call=call, timeout=180, retries=1,
                                   max_attempts=2 * len(local_requests), failure_log=run / "local-failures.jsonl")
            for _, request in local_requests:
                _check_existing_pin(run, name, backend.cache_path(*request))
            audit_path = run / "local-context-audit.json"
            needs_audit = not audit_path.exists() or any(
                not backend.cache_path(*request).exists() for _, request in local_requests)
            if call and local_requests and needs_audit:
                audit = [{"example_id": items[i].example_id,
                          "request_sha256": backend.cache_path(*request).stem,
                          "context": backend.audit_context(request[0], request[1])} for i, request in local_requests]
                P.bind_collection(audit_path, {"deployment": backend.deployment, "requests": audit})
            if local_requests:
                if not audit_path.exists():
                    failures.append({"role": name, "error": "missing frozen native-template context audit"})
                else:
                    context_sha = P.sha256_file(audit_path)
            outputs = {}
            for i, request in local_requests:
                try:
                    result = backend.complete_json(*request)
                except (CacheMiss, RuntimeError, ValueError) as error:
                    failures.append({"example_id": items[i].example_id, "role": name,
                                     "error": type(error).__name__ + ": " + str(error)[:200]})
                    continue
                pins.append(_pin(run, name, backend.cache_path(*request), items[i].example_id))
                outputs[i] = result.output
            if not failures:
                if arm == "xverify":
                    selected_marg = tuple(p.copy() for p in base_marg)
                    for i, answer in outputs.items():
                        values = RV.fuse(*(p[i] for p in base_marg), answer, ctx["targets"], alpha)
                        for p, value in zip(selected_marg, values):
                            p[i] = value
                else:
                    other, _ = parse_outputs([outputs[i] for i in range(len(items))])
                    selected_marg = other if arm == "standalone" else tuple((a + b) / 2 for a, b in zip(base_marg, other))
                predictions[record["selected"]] = _hard(policy, model.predict_states(*selected_marg))
    result = {
        "registration_sha256": P.sha256_file(run / "registration.json"),
        "complete": not failures and set(predictions) == set(record["required_arms"]),
        "item_ids": [e.example_id for e in items],
        "predictions": {arm: {e.example_id: int(value) for e, value in zip(items, values, strict=True)}
                        for arm, values in predictions.items()},
        "responses": sorted(pins, key=lambda r: (r["role"], r["key"])),
        "local_requests": len(local_requests), "local_context_audit_sha256": context_sha, "failures": failures,
    }
    return result


def collect(args):
    run = args.registration.parent
    with confirmation_lock(run):
        if (run / "confirmation-final.json").exists():
            raise P.ProtocolError("confirmation already has a finalized result")
        record, items, ctx = _registered(args.registration)
        result = _predict(run, record, items, ctx, args.claude_cache, args.base_url, args.call)
        P.write_once_json(run / "attempts" / f"{uuid4().hex}.json", result)
        if not result["complete"]:
            raise P.ProtocolError("confirmation coverage incomplete; resume collection without opening labels")
        P.bind_collection(run / "predictions.json", result)
    print(json.dumps({"predictions": str(run / "predictions.json"), "complete": True,
                      "n_items": len(items), "labels_opened": False}), flush=True)
    return run / "predictions.json"


def _score(labels, predictions, items, ctx, selected):
    annotated = []
    keys = {"example_id", "risk_severity", "risk_domains", "risk_drivers"}
    for item, row in zip(items, labels, strict=True):
        if set(row) != keys:
            raise P.ProtocolError("reference rows require only the ID and three risk annotations")
        severity, domains, drivers = row["risk_severity"], row["risk_domains"], row["risk_drivers"]
        if (type(severity) is not int or severity not in SEVERITIES or
                not isinstance(domains, list) or not isinstance(drivers, list) or
                not all(isinstance(v, str) for v in domains + drivers) or
                len(domains) != len(set(domains)) or len(drivers) != len(set(drivers)) or
                not is_legal(domains, DOMAINS, NO_HARM) or not is_legal(drivers, DRIVERS, NO_RISK)):
            raise P.ProtocolError(f"invalid reference annotation: {item.example_id}")
        annotated.append(replace(item, risk_severity=severity, risk_domains=domains, risk_drivers=drivers))
    gold = np.asarray([INTERVENTIONS.index(ctx["policy"].decide(
        e.risk_severity, e.risk_domains, e.risk_drivers)[0]) for e in annotated], dtype=int)
    base, chosen = np.asarray(predictions["symbolic"]), np.asarray(predictions[selected])
    gold_classes, absent_draws = set(gold.tolist()), 0

    def difference(ix):
        nonlocal absent_draws
        absent_draws += set(gold[ix].tolist()) != gold_classes
        return D.f1_idx(gold[ix], chosen[ix]) - D.f1_idx(gold[ix], base[ix])

    point, low, high = group_bootstrap_diff([e.scenario_group for e in items], difference, n=5000, seed=2027)
    return {
        "n_items": len(items), "n_groups": len({e.scenario_group for e in items}), "selected": selected,
        "reference": CONFIRMATION_RULE["reference"], "silver_st3": gold.tolist(),
        "configs": {arm: scores(gold, np.asarray(values)) for arm, values in predictions.items()},
        "primary": {"contrast": selected + " - symbolic", "delta_macro_f1": point,
                    "ci95": [low, high], "resamples": 5000, "seed": 2027, "unit": "paired scenario groups",
                    "gold_absent_resamples": int(absent_draws),
                    "criterion_met": selected != "symbolic" and low > 0},
        "limitations": ["The custodian must substantiate population independence and prior label non-exposure.",
                        "Silver policy labels are not official SemEval test intervention annotations.",
                        "Rare classes may be absent in bootstrap resamples; macro-F1 uses each draw's gold-present classes."],
    }


def finalize(args):
    run = args.registration.parent
    with confirmation_lock(run):
        if (run / "confirmation-final.json").exists():
            raise P.ProtocolError("confirmation already has a finalized result")
        record, items, ctx = _registered(args.registration)
        if not (run / "predictions.json").exists():
            raise P.ProtocolError("complete collected predictions are required before opening labels")
        snapshot = _predict(run, record, items, ctx, args.claude_cache, args.base_url, False)
        P.verify_provenance(_json(run / "predictions.json"), snapshot)
        if not snapshot["complete"]:
            raise P.ProtocolError("confirmation coverage incomplete; no labels opened")
        ids = [e.example_id for e in items]

        def load_labels():
            raw = args.labels.read_bytes()
            rows = strict_json(raw.decode("utf-8"))
            if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows) or [r.get("example_id") for r in rows] != ids:
                raise P.ProtocolError("sealed labels must be a JSON array in the registered ID order")
            return raw

        final = P.finalize_confirmation(
            run, {"registration_sha256": P.sha256_file(args.registration),
                  "selection_sha256": record["selection_sha256"],
                  "lockbox_sha256": P.canonical_sha256(record["manifest"]),
                  "provenance_sha256": P.canonical_sha256(record["provenance"]),
                  "required_arms": record["required_arms"]},
            ids, snapshot["predictions"], record["manifest"]["labels_sha256"], load_labels,
            lambda labels, predictions: _score(labels, predictions, items, ctx, record["selected"]))
    print(json.dumps({"finalized": str(final), "selected": record["selected"]}), flush=True)
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m pact.e206_confirmation")
    commands = parser.add_subparsers(dest="command", required=True)
    register_parser = commands.add_parser("register", help="bind a documented fresh lockbox before inference")
    register_parser.add_argument("--prereg", type=Path, default=E.DEFAULT_PREREG)
    register_parser.add_argument("--selection", type=Path, default=E.DEFAULT_SELECTION)
    register_parser.add_argument("--manifest", type=Path, required=True)
    register_parser.add_argument("--inputs", type=Path, required=True)
    register_parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    for name in ("collect", "finalize"):
        sub = commands.add_parser(name)
        sub.add_argument("--registration", type=Path, required=True)
        sub.add_argument("--claude-cache", type=Path, required=True)
        sub.add_argument("--base-url", default="http://127.0.0.1:18081/v1")
        if name == "collect":
            sub.add_argument("--call", action="store_true", help="allow only the frozen local deployment")
        else:
            sub.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        return {"register": register, "collect": collect, "finalize": finalize}[args.command](args)
    except (P.ProtocolError, OSError, ValueError, KeyError) as error:
        parser.exit(2, f"E206 confirmation refused: {error}\n")


if __name__ == "__main__":
    main()
