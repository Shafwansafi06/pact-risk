"""E203 prospective request preparation and cache-first numerical export.

Training labels never enter model requests. A real model identity must be bound
before collection. E201's live-isolation gate remains authoritative; this module
does not add another transport or paid fallback.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import gpt_ablation as A
from . import gpt_crossmodel as G
from .backends import direct_request, get_backend, risk_request
from .codex_backend import validate_and_normalize
from .data import DATASET_REVISION, Example, ROOT, load_split, sha256
from .e206_protocol import write_once_json
from .estimators import llm as L
from .labels import DOMAINS, DRIVERS, INTERVENTIONS
from .local_backend import digest, strict_json
from .pipeline import DEFAULT_POLICY
from .protocol_integrity import dataset_identity

DRAFT_FORMAT = "pact-e203-draft-v1"


def inputs():
    dataset_identity(ROOT)
    rows = load_split("train")
    if len(rows) != 568 or len({e.scenario_group for e in rows}) != 302:
        raise ValueError("E203 requires the pinned 568 training rows in 302 groups")
    return [Example(e.example_id, e.formatted_interaction, e.proposed_action,
                    scenario_group=e.scenario_group) for e in rows]


def make_plan(with_direct=False):
    rows = inputs()
    policy_text = (ROOT / "policies/illustrative-v1.md").read_text(encoding="utf-8")
    return {
        "format_version": DRAFT_FORMAT, "experiment": "E203", "split": "train",
        "status": "draft-unbound", "model": None, "dataset_revision": DATASET_REVISION,
        "item_manifest": [[e.example_id, e.scenario_group] for e in rows],
        "label_order": A.LABEL_ORDER, "normalization": A.NORMALIZATION,
        "policy_sha256": sha256(DEFAULT_POLICY),
        "policy_text_sha256": sha256(ROOT / "policies/illustrative-v1.md"),
        "evaluator_sha256": A.evaluator_identity(),
        "risk_request_sha256": [G.request_sha(risk_request(e)) for e in rows],
        "direct_request_sha256": ([G.request_sha(direct_request(e, policy_text)) for e in rows]
                                  if with_direct else None),
        "protocol": A.AblationProtocol().record(),
        "logical_requests_per_model": len(rows) * (2 if with_direct else 1),
        "evaluation_kind": "grouped training-set evaluation; not independent confirmation",
    }


def preregister(draft, identity, catalog):
    expected = make_plan(draft.get("direct_request_sha256") is not None)
    if digest(expected) != digest(draft):
        raise ValueError("E203 draft changed or no longer matches input/source provenance")
    if identity.get("model") != identity.get("deployment", {}).get("model_id"):
        raise ValueError("E203 identity and deployment specify different model IDs")
    G.bind_models({"format": G.PLAN_FORMAT, "status": "draft-unbound"}, {"model": identity}, catalog)
    return {**draft, "format_version": A.PREREG_FORMAT, "status": "preregistered",
            "model": {"model_id": identity["model"], "backend": "codex-cli", "identity_sha256": digest(identity)},
            "catalog_receipt_sha256": digest(catalog)}


def collect(prereg, prereg_path, backend):
    """Export only after every required response succeeds; caches resume failures."""
    if prereg.get("status") != "preregistered" or prereg.get("format_version") != A.PREREG_FORMAT:
        raise ValueError("E203 collection requires a bound prospective preregistration")
    prereg_path = Path(prereg_path)
    frozen_sha = sha256(prereg_path)
    if digest(_load(prereg_path)) != digest(prereg):
        raise ValueError("E203 preregistration object differs from its frozen file")
    identity = backend.model_identity()
    if (backend.simulated or identity.get("backend") != "codex-cli"
            or prereg["model"] != {"model_id": backend.model, "backend": "codex-cli", "identity_sha256": digest(identity)}):
        raise ValueError("E203 requires the exact non-simulated frozen Codex deployment")
    draft = make_plan(prereg.get("direct_request_sha256") is not None)
    for key, value in draft.items():
        if key not in {"format_version", "status", "model"} and prereg.get(key) != value:
            raise ValueError(f"E203 preregistration drift: {key}")
    rows = inputs()
    raw_risk, risk_records, direct_probs, direct_records, receipts, cache_inventory = [], [], [], [], [], []
    policy_text = (ROOT / "policies/illustrative-v1.md").read_text(encoding="utf-8")

    def response(req):
        result = backend.complete_json(*req)
        if (result.extra.get("simulated") is not False or result.backend != "codex-cli"
                or result.model != backend.model):
            raise ValueError("A simulated or different model response cannot enter E203")
        output, _ = validate_and_normalize(result.output, req[2])
        receipts.append({"seconds": result.secs, "input_tokens": result.input_tokens,
                         "output_tokens": result.output_tokens, "cached": result.cached})
        record = {"request_sha256": G.request_sha(req), "response_sha256": digest(output)}
        # Numerical receipts have the evaluator's exact three-field schema.
        # Keep original cache-file bindings in a separate, ordered inventory.
        cache_inventory.append({"request_sha256": record["request_sha256"],
                                "cache_sha256": sha256(backend.cache_path(*req))})
        return output, record

    for e in rows:
        output, record = response(risk_request(e))
        values = ([output["severity"][f"s{i}"] for i in range(1, 6)],
                  [output["domains"][L._key(d)] for d in DOMAINS],
                  [output["drivers"][L._key(d)] for d in DRIVERS])
        record["numeric_sha256"] = A.risk_numeric_sha256(*values)
        raw_risk.append(values)
        risk_records.append(record)
    if prereg["direct_request_sha256"] is not None:
        for e in rows:
            output, record = response(direct_request(e, policy_text))
            probs = [output["probs"][L._key(label)] for label in INTERVENTIONS]
            record["numeric_sha256"] = A.direct_numeric_sha256(probs)
            direct_probs.append(probs)
            direct_records.append(record)
    if sha256(prereg_path) != frozen_sha:
        raise ValueError("E203 frozen preregistration changed during collection")
    if digest(make_plan(prereg.get("direct_request_sha256") is not None)) != digest(draft):
        raise ValueError("E203 input/source provenance changed during collection")
    artifact = {key: prereg[key] for key in ("experiment", "split", "dataset_revision", "item_manifest",
                                            "label_order", "normalization", "model")}
    artifact.update(format_version=A.FORMAT, preregistration_sha256=frozen_sha,
                    marginals={key: [row[index] for row in raw_risk]
                               for index, key in enumerate(("severity", "domains", "drivers"))},
                    risk_responses=risk_records,
                    cache_inventory=cache_inventory,
                    direct=({"probs": direct_probs, "policy_sha256": prereg["policy_sha256"],
                             "model": prereg["model"], "responses": direct_records} if direct_records else None),
                    inference_accounting={"logical_responses": len(receipts), "source": "collector-declared",
                                          "cache_hits": sum(r["cached"] is True for r in receipts),
                                          "new_responses": sum(r["cached"] is False for r in receipts),
                                          "timing_scope": "sum of original response records, including cache hits; not this invocation's wall time"})
    for field in ("seconds", "input_tokens", "output_tokens"):
        vals = [r[field] for r in receipts]
        if all(type(v) in (int, float) and 0 <= v < float("inf") for v in vals):
            artifact["inference_accounting"]["total_" + field] = sum(vals)
    return artifact


def _load(path):
    return strict_json(Path(path).read_text(encoding="utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--with-direct", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("preregister")
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--identity", required=True, type=Path)
    p.add_argument("--catalog", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("collect")
    p.add_argument("--prereg", required=True, type=Path)
    p.add_argument("--backend", required=True)
    p.add_argument("--call", action="store_true")
    p.add_argument("--max-attempts", type=int, default=0)
    p.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error("output exists and is write-once; no collection was attempted")
    if args.command == "plan":
        result = make_plan(args.with_direct)
    elif args.command == "preregister":
        result = preregister(_load(args.plan), _load(args.identity), _load(args.catalog))
    else:
        if args.max_attempts < 0 or (args.call and args.max_attempts <= 0):
            raise ValueError("Live collection requires a positive bounded attempt budget")
        backend = get_backend(args.backend, call=args.call, max_attempts=args.max_attempts)
        result = collect(_load(args.prereg), args.prereg, backend)
    write_once_json(args.out, result)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
