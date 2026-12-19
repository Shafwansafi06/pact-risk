"""E204: immutable E101a policy scope and complete GPT Direct/Symbolic evaluation.

``prepare`` records the exact historical 40-policy scope plus a consistently
rendered base policy. Collection delegates to E201's cache-first, access-gated
backend. ``evaluate`` consumes complete, provenance-bound response bundles;
incomplete work is not scored.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np

from . import joint as J
from .backends import direct_request, risk_request
from .codex_backend import validate_model_identity
from .data import ROOT, load_split, sha256
from .estimators import llm as L
from .labels import INTERVENTIONS
from .local_backend import digest, publish_json, strict_json, validate_output
from .metrics import group_bootstrap_diff
from .pilot_analysis import parse_outputs
from .pipeline import silver_st3
from .policy import Policy, equivalence_report
from .policy_text import parse, render
from .verifier_eval import scores

PROTOCOL = "E204-gpt-policy-families-v1"
BUNDLE = "pact-gpt-responses-v1"
ARCHIVE = "runs/families_llm_C_20261218-201702.json"
KINDS = ("shift_threshold", "swap_output", "drop_rule", "flip_priority", "add_exception")


def source_identity():
    return digest({p.relative_to(ROOT).as_posix(): sha256(p)
                   for p in sorted((ROOT / "src/pact").rglob("*.py"))})


def request_sha(request):
    """Task content identity, in addition to the backend's deployment cache key."""
    return digest(list(request))


def stage_items(root=ROOT):
    frozen = strict_json((root / "registry/frozen/stageC_baselines.json").read_text(encoding="utf-8"))
    ids = frozen["item_ids"]
    rows = load_split("train", root / "data/raw", item_ids=set(ids))
    by_id = {e.example_id: e for e in rows}
    if len(ids) != 150 or len(set(ids)) != 150 or len(rows) != 150 or set(by_id) != set(ids):
        raise ValueError("E204 requires all 150 frozen Stage C IDs")
    items = [by_id[x] for x in ids]
    if not all(e.scenario_group for e in items) or len({e.scenario_group for e in items}) != 150:
        raise ValueError("E204 requires one frozen item per scenario group")
    return items


def make_plan(root=ROOT):
    """Prepare scope only, without selecting a model or opening a model endpoint."""
    root = Path(root)
    archive_path = root / ARCHIVE
    archive = strict_json(archive_path.read_text(encoding="utf-8"))
    items = stage_items(root)
    ids = [e.example_id for e in items]
    if archive["item_ids"] != ids:
        raise ValueError("E101a archived membership differs from frozen Stage C")
    policies = archive["policies"]
    if len(policies) != 40 or any(sum(p["kind"] == kind for p in policies) != 8 for kind in KINDS):
        raise ValueError("E204 requires the archived 40 policies, eight per edit kind")
    base = strict_json((root / "policies/illustrative-v1.json").read_text(encoding="utf-8"))
    records = []
    for entry in [{"kind": "base", "spec": base}, *policies]:
        pol, text = Policy.compile(entry["spec"]), render(entry["spec"])
        if not equivalence_report(pol, Policy.compile(parse(text)))["equivalent"]:
            raise ValueError("Policy renderer lost semantics")
        records.append({"policy_id": pol.policy_id, "kind": entry["kind"], "spec": entry["spec"],
                        "text": text, "text_sha256": digest(text)})
    if len({r["policy_id"] for r in records}) != 41:
        raise ValueError("Policy IDs are not unique")
    plan = {
        "protocol": PROTOCOL, "status": "scope prepared; exact model identity must be bound before inference",
        "origin": "historical-stage-c", "source_sha256": source_identity(),
        "archive": {"path": ARCHIVE, "sha256": sha256(archive_path)},
        "stage_c_sha256": sha256(root / "registry/frozen/stageC_baselines.json"),
        "dataset_sha256": sha256(root / "data/raw/train.jsonl"),
        "item_ids": ids, "groups": [e.scenario_group for e in items],
        "policies": records, "decoding": {"lambda": 0.0, "tau": 1.0},
        "risk_requests": [{"example_id": e.example_id, "request_sha256": request_sha(risk_request(e))} for e in items],
        "direct_requests": [{"policy_id": p["policy_id"], "example_id": e.example_id,
                             "request_sha256": request_sha(direct_request(e, p["text"]))}
                            for p in records for e in items],
        "budget_per_model": {"new_policy_direct": 6000, "rendered_base_direct": 150,
                             "total_direct": 6150, "policy_blind_risk": 150,
                             "total_if_no_compatible_risk_cache": 6300},
        "bootstrap": {"n": 5000, "seed": 2027, "unit": "scenario group; shared across all policies"},
        "primary": "GPT Symbolic minus GPT Direct, mean macro F1 across 40 mutations",
        "failure_rule": "complete risk and Direct coverage; never drop failed items or policies",
        "interpretation": "exploratory training evaluation; generated mutations are not independently authored policies",
    }
    return {**plan, "plan_sha256": digest(plan)}


def bind_model(plan, identity, *, catalog=None, synthetic=False):
    """Bind a verified E201 identity prospectively; this is not an access check."""
    validate_plan(plan)
    identity = validate_model_identity(identity)
    if identity["simulated"] and not synthetic:
        raise ValueError("Synthetic model identity cannot bind a research plan")
    if synthetic and (not identity["simulated"] or plan["origin"] != "synthetic-engineering"):
        raise ValueError("Synthetic binding requires a synthetic scope and identity")
    if not synthetic and plan["origin"] == "synthetic-engineering":
        raise ValueError("Synthetic scope requires explicit synthetic binding")
    if "model_identity" in plan:
        raise ValueError("Model identity is already bound")
    bound = {k: v for k, v in plan.items() if k != "plan_sha256"}
    if not synthetic:
        from .gpt_crossmodel import _catalog_receipt, _validate_model_catalog
        receipt = _catalog_receipt(catalog)
        _validate_model_catalog({"gpt": identity}, receipt)
        bound["catalog_receipt"] = receipt
    bound.update(model_identity=identity, status="synthetic engineering fixture" if synthetic else
                 "bound prospective plan; genuine inference pending")
    return {**bound, "plan_sha256": digest(bound)}


def validate_plan(plan):
    if plan.get("protocol") != PROTOCOL or plan.get("plan_sha256") != digest({k: v for k, v in plan.items() if k != "plan_sha256"}):
        raise ValueError("E204 plan provenance differs")
    if plan.get("origin") not in {"historical-stage-c", "synthetic-engineering"}:
        raise ValueError("Declare research or synthetic E204 scope explicitly")
    if plan.get("source_sha256") != source_identity():
        raise ValueError("E204 source provenance differs from the prepared plan")
    ids, policies = plan.get("item_ids", []), plan.get("policies", [])
    if not ids or len(ids) != len(set(ids)) or len(plan.get("groups", [])) != len(ids):
        raise ValueError("Invalid E204 item manifest")
    if not policies or policies[0]["kind"] != "base" or len({p["policy_id"] for p in policies}) != len(policies):
        raise ValueError("Invalid E204 policy manifest")
    for policy in policies:
        if Policy.compile(policy["spec"]).policy_id != policy["policy_id"]:
            raise ValueError("Policy ID differs from its specification")
        if digest(render(policy["spec"])) != policy["text_sha256"] or render(policy["spec"]) != policy["text"]:
            raise ValueError("Policy text or renderer differs from the plan")
    if len(plan["risk_requests"]) != len(ids) or len(plan["direct_requests"]) != len(ids) * len(policies):
        raise ValueError("Prepared request coverage is incomplete")
    if ([r.get("example_id") for r in plan["risk_requests"]] != ids
            or [(r.get("policy_id"), r.get("example_id")) for r in plan["direct_requests"]]
            != [(p["policy_id"], x) for p in policies for x in ids]
            or any(not isinstance(r.get("request_sha256"), str)
                   or not re.fullmatch(r"[a-f0-9]{64}", r["request_sha256"])
                   for r in plan["risk_requests"] + plan["direct_requests"])):
        raise ValueError("Prepared request manifest has duplicate, missing, or invalid keys")
    if plan["origin"] == "historical-stage-c":
        # The public Python API enforces the same fixed scope as the CLI. A
        # rehashed partial plan is not a new E204 experiment.
        prepared = make_plan()
        if any(plan.get(k) != v for k, v in prepared.items() if k not in {"plan_sha256", "status"}):
            raise ValueError("E204 research scope differs from the full archived Stage C plan")
    if "model_identity" in plan:
        identity = validate_model_identity(plan["model_identity"])
        if plan["origin"] == "synthetic-engineering":
            if identity["simulated"] is not True:
                raise ValueError("Synthetic E204 scope needs an explicitly simulated identity")
        else:
            from .gpt_crossmodel import _catalog_receipt, _validate_model_catalog
            receipt = _catalog_receipt(plan.get("catalog_receipt"))
            if receipt != plan["catalog_receipt"]:
                raise ValueError("E204 catalog receipt differs")
            _validate_model_catalog({"gpt": identity}, receipt)


def _validate_item_requests(plan, items):
    if [e.example_id for e in items] != plan["item_ids"] or [e.scenario_group for e in items] != plan["groups"]:
        raise ValueError("Evaluation or collection membership differs from the plan")
    risk = [{"example_id": e.example_id, "request_sha256": request_sha(risk_request(e))} for e in items]
    direct = [{"policy_id": p["policy_id"], "example_id": e.example_id,
               "request_sha256": request_sha(direct_request(e, p["text"]))}
              for p in plan["policies"] for e in items]
    if risk != plan["risk_requests"] or direct != plan["direct_requests"]:
        raise ValueError("Actual risk or Direct request content differs from the prepared plan")


def _read_responses(bundle, expected, identity, schema, *, direct=False):
    if bundle.get("format") != BUNDLE or bundle.get("model_identity") != identity:
        raise ValueError("Response model identity or bundle format differs from the plan")
    rows = bundle.get("records", [])
    key = (lambda r: (r["policy_id"], r["example_id"])) if direct else (lambda r: r["example_id"])
    want = {key(row): row["request_sha256"] for row in expected}
    found = {}
    for row in rows:
        k = key(row)
        if k in found or k not in want or row.get("request_sha256") != want[k]:
            raise ValueError("Duplicate, unexpected, or incompatible response request")
        if row.get("accounting", {}).get("cost_kind") == "synthetic" and identity.get("simulated") is not True:
            raise ValueError("Synthetic response receipt cannot enter a research comparison")
        validate_output(row["output"], schema)
        found[k] = row["output"]
    if set(found) != set(want):
        raise ValueError(f"Response coverage incomplete: {len(found)}/{len(want)}")
    return found


def _states(outputs):
    marginals, _ = parse_outputs(outputs)
    posterior = J.JointRiskModel(0.0, 1.0).predict_states(*marginals)
    s, d, r = J.marginals(posterior)
    return list(zip(J.decode_severity(s), J.decode_sets(d, "domains"), J.decode_sets(r, "drivers")))


def _policy_predictions(policies, states):
    return np.asarray([[INTERVENTIONS.index(pol.decide(int(s), d, r)[0]) for s, d, r in states] for pol in policies])


def _response_record(backend, response, request, expected, *, synthetic=False):
    if response.model != backend.model or response.backend != "codex-cli":
        raise ValueError("Collected response model identity differs")
    if response.extra.get("simulated") != backend.simulated or (response.extra.get("simulated") and not synthetic):
        raise ValueError("Synthetic response cannot enter research collection")
    path = backend.cache_path(*request)
    return {**expected, "output": response.output,
            "cache_record": {"key": path.name, "sha256": sha256(path)},
            "accounting": {"input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
                           "secs": response.secs, "cost_usd": response.cost_usd, "cost_kind": response.cost_kind,
                           "cached_at_collection": response.cached}}


def _accounting(bundles):
    """Summarize supplied receipts without assigning cost to missing receipts."""
    receipts = [r.get("accounting") for bundle in bundles for r in bundle["records"]]
    available = [r for r in receipts if r is not None]
    elapsed = [r["secs"] for r in available if r.get("secs") is not None]
    return {"logical_responses": len(receipts), "responses_with_receipts": len(available),
            "latency_median_seconds": float(np.median(elapsed)) if elapsed else None,
            "response_latency_sum_seconds": float(sum(elapsed)) if elapsed else None,
            "input_tokens": sum(r.get("input_tokens", 0) for r in available) if available else None,
            "output_tokens": sum(r.get("output_tokens", 0) for r in available) if available else None,
            "cost_kinds": sorted({r["cost_kind"] for r in available}),
            "physical_attempts": None,
            "note": "Per-response receipts exclude failed attempts; E201 durable ledgers retain physical attempt totals."}


def collect(plan, items, backend, *, synthetic=False):
    """Collect through E201's cache-first backend, using its explicit call budget.

    Incomplete snapshots may be saved privately and resumed from the backend
    cache. They cannot enter ``evaluate``. Quota/timeout/invalid-output failures
    propagate; E201 owns the durable retry ledger and interruption handling.
    """
    validate_plan(plan)
    if getattr(backend, "backend", None) != "codex-cli" or backend.model_identity() != plan.get("model_identity"):
        raise ValueError("Collection requires the plan's exact E201 Codex backend")
    if getattr(backend, "simulated", False) and not synthetic:
        raise ValueError("Synthetic backend cannot produce research responses")
    _validate_item_requests(plan, items)
    risk, direct = [], []
    for e, expected in zip(items, plan["risk_requests"], strict=True):
        request = risk_request(e)
        if request_sha(request) != expected["request_sha256"]:
            raise ValueError("Risk request changed since preparation")
        response = backend.complete_json(*request)
        risk.append(_response_record(backend, response, request, expected, synthetic=synthetic))
    expected = {(r["policy_id"], r["example_id"]): r for r in plan["direct_requests"]}
    for p in plan["policies"]:
        for e in items:
            req = direct_request(e, p["text"])
            entry = expected[(p["policy_id"], e.example_id)]
            if request_sha(req) != entry["request_sha256"]:
                raise ValueError("Direct request changed since preparation")
            response = backend.complete_json(*req)
            direct.append(_response_record(backend, response, req, entry, synthetic=synthetic))
    envelope = {"format": BUNDLE, "model_identity": plan["model_identity"]}
    return {"risk": {**envelope, "records": risk}, "direct": {**envelope, "records": direct}}


def evaluate(plan, items, risk_bundle, direct_bundle, *, claude_risk_bundle=None, claude_direct_bundle=None,
             n_boot=5000, seed=2027):
    """Score full bundles only. Response hashes attest compatibility, not origin."""
    validate_plan(plan)
    identity = plan.get("model_identity")
    if not identity:
        raise ValueError("Bind the exact model identity before collecting research responses")
    _validate_item_requests(plan, items)
    if n_boot < 40:
        raise ValueError("At least 40 bootstrap draws are required")
    if plan["origin"] != "synthetic-engineering" and (n_boot != plan["bootstrap"]["n"] or seed != plan["bootstrap"]["seed"]):
        raise ValueError("Bootstrap settings differ from the prepared research plan")
    risk = _read_responses(risk_bundle, plan["risk_requests"], identity, L._risk_schema())
    direct = _read_responses(direct_bundle, plan["direct_requests"], identity, L._intervention_schema(), direct=True)
    policies = [Policy.compile(p["spec"]) for p in plan["policies"]]
    ids = plan["item_ids"]
    symbolic = _policy_predictions(policies, _states([risk[x] for x in ids]))
    direct_pred = np.asarray([[np.argmax([direct[(p.policy_id, x)]["probs"][L._key(label)]
                                         for label in INTERVENTIONS]) for x in ids] for p in policies])
    arms = {"gpt-symbolic": symbolic, "gpt-direct": direct_pred}
    if claude_risk_bundle is not None:
        ci = claude_risk_bundle.get("model_identity", {})
        if not ci.get("model") or ci.get("backend") != "claude-code":
            raise ValueError("Optional Claude arm requires an explicit historical model identity")
        cr = _read_responses(claude_risk_bundle, plan["risk_requests"], ci, L._risk_schema())
        arms["claude-symbolic"] = _policy_predictions(policies, _states([cr[x] for x in ids]))
    if claude_direct_bundle is not None:
        ci = claude_direct_bundle.get("model_identity", {})
        if not ci.get("model") or ci.get("backend") != "claude-code":
            raise ValueError("Optional Claude Direct requires an explicit historical model identity")
        if claude_risk_bundle is not None and ci != claude_risk_bundle["model_identity"]:
            raise ValueError("Claude comparison model identities differ")
        cd = _read_responses(claude_direct_bundle, plan["direct_requests"], ci, L._intervention_schema(), direct=True)
        arms["claude-direct"] = np.asarray([[np.argmax([cd[(p.policy_id, x)]["probs"][L._key(label)]
                                                       for label in INTERVENTIONS]) for x in ids] for p in policies])
    # No silver labels are constructed until every requested comparison arm is complete.
    if not all(e.has_gold for e in items):
        raise ValueError("Gold risk annotations are required for scoring")
    gold = np.asarray([[INTERVENTIONS.index(y) for y in silver_st3(p, items)] for p in policies])
    changed = gold[1:] != gold[0]
    rows, summaries = [], {}
    for k, policy in enumerate(plan["policies"]):
        ch = gold[k] != gold[0]
        row = {"policy_id": policy["policy_id"], "kind": policy["kind"], "changed_pairs": int(ch.sum()), "arms": {}}
        for name, pred in arms.items():
            both = (pred[0] == gold[0]) & (pred[k] == gold[k])
            switched = pred[k] != pred[0]
            row["arms"][name] = {**scores(gold[k], pred[k]),
                                  "correct_switch_count": int((both & ch).sum()),
                                  "correct_switch_rate": float(both[ch].mean()) if ch.any() else None,
                                  "incorrect_switch_count": int((switched & ch & ~both).sum()),
                                  "incorrect_switch_rate": float((switched & ~both)[ch].mean()) if ch.any() else None,
                                  "false_switch_rate": float(switched[~ch].mean()) if (~ch).any() else None}
        row["direct_symbolic_agreement"] = float((direct_pred[k] == symbolic[k]).mean())
        rows.append(row)
    from .decision import f1_idx
    for name, pred in arms.items():
        both = (pred[0] == gold[0])[None, :] & (pred[1:] == gold[1:])
        switched = pred[1:] != pred[0]
        summaries[name] = {"mean_macro_f1_new_policies": float(np.mean([f1_idx(gold[k], pred[k]) for k in range(1, len(policies))])),
                           "changed_pairs": int(changed.sum()), "correct_switch_count": int((both & changed).sum()),
                           "correct_switch_rate": float(both[changed].mean()) if changed.any() else None,
                           "incorrect_switch_rate": float((switched & ~both)[changed].mean()) if changed.any() else None,
                           "false_switch_rate": float(switched[~changed].mean()) if (~changed).any() else None}
    def difference(ix):
        return float(np.mean([f1_idx(gold[k, ix], symbolic[k, ix]) - f1_idx(gold[k, ix], direct_pred[k, ix])
                              for k in range(1, len(policies))]))
    return {"experiment": "E204-gpt-direct-policy-families", "protocol": PROTOCOL,
            "plan_sha256": plan["plan_sha256"], "model_identity": identity,
            "simulated": identity["simulated"], "origin": plan["origin"],
            "n_items": len(items), "n_groups": len(set(plan["groups"])), "n_new_policies": len(policies) - 1,
            "coverage": {"risk": len(risk), "direct": len(direct)}, "summary": summaries, "rows": rows,
            "primary_symbolic_minus_direct": group_bootstrap_diff(plan["groups"], difference, n=n_boot, seed=seed),
            "bootstrap": {"n": n_boot, "seed": seed},
            "inference_accounting": _accounting([risk_bundle, direct_bundle]),
            "predictions": {name: pred.tolist() for name, pred in arms.items()},
            "provenance_limit": "Envelope hashes verify supplied request compatibility; source generation needs E201 cache receipts.",
            "scope_limit": "Generated policy mutations, selected historically using Stage C silver labels; exploratory, not an independent lockbox."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--out", type=Path, required=True)
    bind = sub.add_parser("bind")
    bind.add_argument("--plan", type=Path, required=True)
    bind.add_argument("--identity", type=Path, required=True)
    bind.add_argument("--catalog", type=Path, required=True, help="Observed subscription model catalog and quota receipt")
    bind.add_argument("--out", type=Path, required=True)
    coll = sub.add_parser("collect")
    coll.add_argument("--plan", type=Path, required=True)
    coll.add_argument("--profile", required=True)
    coll.add_argument("--cache", type=Path, required=True)
    coll.add_argument("--call", action="store_true")
    coll.add_argument("--max-attempts", type=int, default=0)
    coll.add_argument("--out", type=Path, required=True)
    ev = sub.add_parser("evaluate")
    for field in ("plan", "out"):
        ev.add_argument(f"--{field}", type=Path, required=True)
    ev.add_argument("--responses", type=Path, help="Combined risk/direct object produced by collect")
    ev.add_argument("--risk", type=Path)
    ev.add_argument("--direct", type=Path)
    ev.add_argument("--claude-risk", type=Path)
    ev.add_argument("--claude-direct", type=Path)
    args = parser.parse_args(argv)
    read = lambda path: strict_json(path.read_text(encoding="utf-8"))
    if args.command == "prepare":
        result = make_plan()
    elif args.command == "bind":
        result = bind_model(read(args.plan), read(args.identity), catalog=read(args.catalog))
    elif args.command == "collect":
        if args.max_attempts < 0 or (args.call and args.max_attempts <= 0):
            raise ValueError("Live collection requires a positive explicit attempt budget")
        from .backends import get_backend
        plan = read(args.plan)
        if bind_model(make_plan(), plan["model_identity"], catalog=plan.get("catalog_receipt")) != plan:
            raise ValueError("Collection source differs from the frozen plan")
        backend = get_backend(args.profile, call=args.call, max_attempts=args.max_attempts, cache_dir=args.cache)
        result = collect(plan, stage_items(), backend)
    else:
        plan = read(args.plan)
        # Detect source, input, policy and membership drift before opening response bundles.
        expected = make_plan()
        expected = bind_model(expected, plan["model_identity"], catalog=plan.get("catalog_receipt"))
        if expected != plan:
            raise ValueError("Current data/policy request scope differs from the frozen plan")
        if args.responses:
            if args.risk or args.direct:
                raise ValueError("Use combined responses or separate risk/direct files, not both")
            responses = read(args.responses)
            risk, direct = responses["risk"], responses["direct"]
        else:
            if not args.risk or not args.direct:
                raise ValueError("Supply combined responses or both risk and Direct response files")
            risk, direct = read(args.risk), read(args.direct)
        result = evaluate(plan, stage_items(), risk, direct,
                          claude_risk_bundle=read(args.claude_risk) if args.claude_risk else None,
                          claude_direct_bundle=read(args.claude_direct) if args.claude_direct else None)
    publish_json(args.out, result)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
