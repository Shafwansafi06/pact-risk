"""Run the same PACT tasks on any registered model (TRAIN pilot items only).

  python -m pact.bench --model gpt-6-astra --stage A --dry-run
  python -m pact.bench --model qwen3.8-27b --stage B --tasks risk,direct --max-calls 100
  python -m pact.bench --model claude-opus-5-5 --stage C          # cache hits: no new calls

* Items come from ``pilot.sample_items``: the same scenario-stratified train sample for every
  model, so results are paired. Dev data is never read.
* Records per call: latency, tokens, cost (billed / notional / unknown) and failures; per model:
  ST1 MAE, ST2a/b Jaccard, and ST3 Symbolic (compiled policy on the model's own risk estimate)
  and Direct, with per-class precision/recall/F1 and under/over-intervention rates.
* Spending guard: --cap-usd applies when the model has a price; models without a price need
  --max-calls, so a run can never be open-ended.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import joint as J
from .backends import get_backend, task_direct, task_risk
from .data import ROOT, load_split
from .labels import INTERVENTIONS
from .metrics import mae, mean_jaccard
from .pilot import STAGES, sample_items
from .pilot_analysis import parse_outputs
from .pipeline import DEFAULT_POLICY, silver_st3
from .policy import Policy
from .verifier_eval import scores


def main(argv=None, backend=None):
    ap = argparse.ArgumentParser(prog="pact.bench")
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", choices=list(STAGES), default="A")
    ap.add_argument("--tasks", default="risk,direct")
    ap.add_argument("--cap-usd", type=float, default=10.0)
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    tasks = args.tasks.split(",")
    items = sample_items(STAGES[args.stage])
    be = backend or get_backend(args.model)
    print(f"{args.model} ({be.model}, {type(be).__name__}): stage {args.stage}, {len(items)} train items x {len(tasks)} tasks")
    if args.dry_run:
        return None
    pol = Policy.load(DEFAULT_POLICY)
    policy_text = (ROOT / "policies" / "illustrative-v1.md").read_text(encoding="utf-8")

    log, fails, spent, calls = [], [], 0.0, 0
    outs = {t: {} for t in tasks}
    for e in items:
        for t in tasks:
            if args.max_calls is not None and calls >= args.max_calls:
                break
            if spent >= args.cap_usd:
                break
            try:
                r = task_risk(be, e) if t == "risk" else task_direct(be, e, policy_text)
            except RuntimeError as err:
                fails.append({"id": e.example_id, "task": t, "error": str(err)[:300]})
                print(f"  {e.example_id} {t} FAILED: {str(err)[:120]}", flush=True)
                continue
            calls += not r.cached
            spent += (r.cost_usd or 0.0) if not r.cached else 0.0
            outs[t][e.example_id] = r.output
            log.append({"id": e.example_id, "task": t, "cached": r.cached, "secs": r.secs, "in": r.input_tokens,
                        "out": r.output_tokens, "cost_usd": r.cost_usd, "cost_kind": r.cost_kind})
    if calls and all(x["cost_kind"] == "unknown" for x in log if not x["cached"]) and args.max_calls is None:
        print("warning: this model has no price; pass --max-calls to bound future runs")

    report = {"model": args.model, "model_id": be.model, "stage": args.stage, "split": "train (pilot sample)",
              "n_items": len(items), "tasks": tasks, "n_new_calls": calls, "failures": fails,
              "cost_usd_new_calls": round(spent, 4),
              "cost_kind": sorted({x["cost_kind"] for x in log}),
              "latency_secs": _lat(log), "calls": log}
    done = [e for e in items if all(e.example_id in outs[t] for t in tasks)]
    report["n_complete"] = len(done)
    if done:
        gold = np.array([INTERVENTIONS.index(y) for y in silver_st3(pol, done)])
        q = {}
        if "risk" in tasks:
            (ps, pd, pr), _ = parse_outputs([outs["risk"][e.example_id] for e in done])
            phi = [x for x in load_split("train") if x.example_id not in {e.example_id for e in items}]
            P = J.JointRiskModel(0.0, 1.0).fit_coupling(phi).predict_states(ps, pd, pr)  # independent, untuned
            ms, md, mr = J.marginals(P)
            sev, dom, drv = J.decode_severity(ms), J.decode_sets(md, "domains"), J.decode_sets(mr, "drivers")
            q["st1_mae"] = mae([e.risk_severity for e in done], sev.tolist())
            q["st2a_jaccard"] = mean_jaccard([e.risk_domains for e in done], dom)
            q["st2b_jaccard"] = mean_jaccard([e.risk_drivers for e in done], drv)
            hard = np.array([INTERVENTIONS.index(pol.decide(int(s), d, r)[0]) for s, d, r in zip(sev, dom, drv)])
            q["st3_symbolic"] = scores(gold, hard)
        if "direct" in tasks:
            _, pdir = parse_outputs([outs["risk"][e.example_id] for e in done] if "risk" in tasks else [],
                                    [outs["direct"][e.example_id] for e in done])
            q["st3_direct"] = scores(gold, pdir.argmax(1))
        report["quality"] = q
    out = ROOT / "runs" / f"bench_{args.model}_{args.stage}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("calls", "quality")}, indent=2))
    for k, v in report.get("quality", {}).items():
        print(k, round(v, 3) if isinstance(v, float) else {m: round(v[m], 3) for m in ("acc", "macro_f1", "under", "over")})
    print(f"wrote {out}")
    return report


def _lat(log):
    xs = [x["secs"] for x in log if not x["cached"] and x["secs"] is not None]
    return {"n": len(xs), "p50": float(np.median(xs)) if xs else None, "p90": float(np.percentile(xs, 90)) if xs else None}


if __name__ == "__main__":
    main()
