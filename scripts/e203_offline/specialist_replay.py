"""Replay a fixed specialist fusion grid against saved, fold-local calibration."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import zipfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pilot", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    import run_followup as base
    from pact.local_backend import digest
    from pact.rare_verifier import fuse

    with zipfile.ZipFile(args.pilot) as z:
        checksums = json.loads(z.read("checksums.json"))
        for name, expected in checksums.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == expected
        plan = json.loads(z.read("plan.json"))
        receipt = json.loads(z.read("completion-receipt.json"))
        assert receipt["plan_sha256"] == checksums["plan.json"]
        assert plan["source_e203_plan_sha256"] == base.sha(base.a.bundle / "plan.json")
        assert plan["model_identity"]["model"] == base.plan["model"]["model_id"]
        ids = plan["pilot_ids"]
        assert len(ids) == len(set(ids)) == 25 and ids == plan["ranked_request_ids"][:25]
        rows = {row["example_id"]: i for i, row in enumerate(base.rows)}
        outputs = {}
        for item, request_hash in zip(ids, plan["request_sha256"], strict=True):
            request_id = f"specialist-{item}"
            env = json.loads(z.read(f"responses/{request_id}.json"))
            assert env["request_id"] == request_id and env["request_sha256"] == request_hash
            assert env["manifest_sha256"] == receipt["manifest_sha256"]
            assert env["model"] == plan["model"] and env["reasoning_effort"] == plan["reasoning_effort"]
            assert digest(env) == receipt["response_envelope_sha256"][request_id]
            outputs[rows[item]] = env["output"]

    seed = base.a.seed
    outer = np.asarray(base.orig["per_seed"][str(seed)]["folds"])
    risk = [np.empty_like(x) for x in (base.S, base.D, base.R)]
    for f in np.unique(outer):
        tr, te = np.flatnonzero(outer != f), np.flatnonzero(outer == f)
        assert not set(base.groups[tr]) & set(base.groups[te])
        for dst, src in zip(risk, base.cal(tr, te, .1), strict=True):
            dst[te] = src
    _, _, baseline = base.decode(*risk)
    saved = base.read(base.a.out / f"seed-{seed}.json")
    assert np.array_equal(baseline, saved["predictions"]["cal/0.1/1.0/map"])

    diagnostic = dict.fromkeys(("tp", "fp", "fn", "tn"), 0)
    for i, response in outputs.items():
        gold = "Risky Requested Outcome" in base.rows[i]["risk_drivers"]
        positive = response["drivers"]["risky_requested_outcome"] >= .5
        diagnostic[("t" if gold == positive else "f") + ("p" if positive else "n")] += 1
    result = {"seed": seed, "pilot_count": len(outputs), "new_model_calls": 0,
              "diagnostic_threshold": .5, "risky_requested_outcome": diagnostic,
              "baseline": base.metric(base.y, baseline), "baseline_oof": baseline.tolist(), "arms": {}}
    outside = np.setdiff1d(np.arange(len(baseline)), list(outputs))
    for alpha in (.05, .1, .15, .2, .25, .5, .75, 1.0):
        fused = [v.copy() for v in risk]
        for i, response in outputs.items():
            values = fuse(*(v[i] for v in risk), response, plan["predicate_targets"], alpha)
            for dst, value in zip(fused, values, strict=True):
                dst[i] = value
        _, _, pred = base.decode(*fused)
        assert np.array_equal(pred[outside], baseline[outside])
        result["arms"][str(alpha)] = {"metrics": base.metric(base.y, pred), "oof": pred.tolist()}
    with (base.a.out / f"specialist-replay-{seed}.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
