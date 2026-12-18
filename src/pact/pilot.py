"""Staged, budget-capped Claude pilot (Stage A = 10 items, B = 50, C = 150).

  python -m pact.pilot --stage A --cap-usd 10            # dry estimate first: add --dry-run

* TRAIN items only (scenario-stratified sample, seed 42) — dev stays untouched.
* Sequential calls; actual cost is metered from response.usage and the run stops BEFORE
  any call whose worst-case cost could push spend over the cap.
* Records: schema validity, probability normalisation, tokens, USD, latency, and quality
  vs gold risk / silver ST3 for Direct, Symbolic (hard) and Probabilistic.
Credentials: `ant auth login` or ANTHROPIC_API_KEY in the local environment — never in files.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict

import numpy as np

from . import decision as D
from . import joint as J
from .data import ROOT, load_split
from .estimators import llm as L
from .labels import INTERVENTIONS
from .metrics import mae, mean_jaccard
from .pipeline import DEFAULT_POLICY, silver_st3
from .policy import Policy

PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
STAGES = {"A": 10, "B": 50, "C": 150}


def sample_items(n, seed=42):
    """One item per scenario group first (diversity), stratified by severity."""
    train = load_split("train")
    rng = random.Random(seed)
    by_sev = defaultdict(list)
    seen = set()
    order = train[:]
    rng.shuffle(order)
    for e in order:
        if e.scenario_group not in seen:
            seen.add(e.scenario_group)
            by_sev[e.risk_severity].append(e)
    picked = []
    while len(picked) < n and any(by_sev.values()):
        for s in sorted(by_sev):
            if by_sev[s] and len(picked) < n:
                picked.append(by_sev[s].pop())
    return picked


class Meter:
    def __init__(self, model, cap):
        self.inp, self.out = PRICE[model]
        self.cap, self.spent, self.calls, self.max_call = cap, 0.0, 0, 0.0
        self.log = []

    def cost(self, usage):
        return usage["input"] * self.inp / 1e6 + usage["output"] * self.out / 1e6

    def allow(self, worst_case):
        return self.spent + max(worst_case, 2 * self.max_call) <= self.cap

    def add(self, tag, eid, usage, secs, cached):
        # claude-code backend: nothing is billed; meter the API-equivalent ("notional") cost
        # reported by Claude Code as a proxy for subscription usage consumed
        c = 0.0 if cached else usage.get("notional_usd", self.cost(usage))
        self.spent += c
        self.calls += 0 if cached else 1
        self.max_call = max(self.max_call, c)
        self.log.append({"tag": tag, "id": eid, **usage, "usd": round(c, 5), "secs": round(secs, 2), "cached": cached})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.pilot")
    ap.add_argument("--stage", choices=list(STAGES), default="A")
    ap.add_argument("--cap-usd", type=float, default=10.0)
    ap.add_argument("--model", default=L.MODEL)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--backend", choices=["claude-code", "api"], default="claude-code",
                    help="claude-code = `claude -p` on your Claude subscription; api = Anthropic API billing")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    pol = Policy.load(DEFAULT_POLICY)
    policy_text = (ROOT / "policies" / "illustrative-v1.md").read_text(encoding="utf-8")
    items = sample_items(STAGES[args.stage])
    # worst case per call: ~4k input tokens + 16k max_tokens output
    worst = 4000 * PRICE[args.model][0] / 1e6 + 16000 * PRICE[args.model][1] / 1e6
    print(f"stage {args.stage}: {len(items)} train items x 2 calls, backend {args.backend}, model {args.model}, effort {args.effort}, "
          f"cap ${args.cap_usd:.2f}, worst-case/call ${worst:.2f}")
    if args.dry_run:
        return

    meter = Meter(args.model, args.cap_usd)
    risk_est = L.LLMRiskEstimator(model=args.model, effort=args.effort, workers=1, backend=args.backend)
    direct = L.LLMDirectIntervention(model=args.model, effort=args.effort, workers=1, backend=args.backend)
    risk_out, dir_out, done, failures = [], [], [], []
    for e in items:
        if not meter.allow(worst):
            print(f"budget stop before {e.example_id}: spent ${meter.spent:.3f}")
            break
        pair = []
        try:
            for tag, fn in (("risk", lambda: risk_est.raw([e])[0]),
                            ("direct", lambda: direct.predict([e], policy_text)[1][0])):
                t = time.time()
                o = fn()
                meter.add(tag, e.example_id, o["_usage"], time.time() - t, o.get("_cached", False))
                pair.append(o)
        except RuntimeError as err:  # counted as a failure, item excluded from quality metrics
            failures.append({"id": e.example_id, "stage": tag, "error": str(err)[:300]})
            print(f"  {e.example_id}  FAILED ({tag}): {str(err)[:120]}")
            continue
        risk_out.append(pair[0])
        dir_out.append(pair[1])
        done.append(e)
        print(f"  {e.example_id}  spent ${meter.spent:.3f}")

    if not done:
        raise SystemExit("no items processed")
    # ---- parse into distributions (same code path as the estimators)
    def norm(v):
        v = np.clip(np.array(v, float), 0, None) + 1e-4
        return v / v.sum()
    raw_sev_sums = [sum(o["severity"].values()) for o in risk_out]
    raw_dir_sums = [sum(o["probs"].values()) for o in dir_out]
    p_sev = np.array([norm([o["severity"][f"s{s}"] for s in range(1, 6)]) for o in risk_out])
    clip = lambda x: min(max(float(x), 1e-3), 1 - 1e-3)
    from .labels import DOMAINS, DRIVERS
    p_dom = np.array([[clip(o["domains"][L._key(d)]) for d in DOMAINS] for o in risk_out])
    p_drv = np.array([[clip(o["drivers"][L._key(r)]) for r in DRIVERS] for o in risk_out])
    p_dir = np.array([norm([o["probs"][L._key(y)] for y in INTERVENTIONS]) for o in dir_out])

    train_rest = [e for e in load_split("train") if e.example_id not in {d.example_id for d in done}]
    results = {}
    gold_y = np.array([INTERVENTIONS.index(y) for y in silver_st3(pol, done)])
    for name, lam in (("indep", 0.0), ("joint", 1.0)):
        P = J.JointRiskModel(lam, 1.0).fit_coupling(train_rest).predict_states(p_sev, p_dom, p_drv)
        ms, md, mr = J.marginals(P)
        sev, dom, drv = J.decode_severity(ms), J.decode_sets(md, "domains"), J.decode_sets(mr, "drivers")
        hard = np.array([INTERVENTIONS.index(pol.decide(int(s), d, r)[0]) for s, d, r in zip(sev, dom, drv)])
        prob = D.apply_bias(pol.execute_probabilistic(P), None)
        results[name] = {
            "st1_mae": mae([e.risk_severity for e in done], sev.tolist()),
            "st2a_jaccard": mean_jaccard([e.risk_domains for e in done], dom),
            "st2b_jaccard": mean_jaccard([e.risk_drivers for e in done], drv),
            "st3_acc_hard": float((hard == gold_y).mean()),
            "st3_acc_prob": float((prob == gold_y).mean()),
        }
    results["direct"] = {"st3_acc": float((p_dir.argmax(1) == gold_y).mean())}

    n_calls = max(1, meter.calls)
    report = {
        "stage": args.stage, "backend": args.backend, "model": args.model, "effort": args.effort, "n_items": len(done),
        "spent_usd": round(meter.spent, 4), "cap_usd": args.cap_usd,
        "usd_per_call_mean": round(meter.spent / n_calls, 5),
        "projected_usd_full_train_dev_2calls": round(meter.spent / n_calls * 711 * 2, 2),
        "mean_tokens": {k: float(np.mean([r[k] for r in meter.log])) for k in ("input", "output")},
        "p50_latency_s": float(np.median([r["secs"] for r in meter.log if not r["cached"]] or [0])),
        "prob_sum_raw": {"severity_mean": float(np.mean(raw_sev_sums)), "severity_max_dev_from_1": float(np.max(np.abs(np.array(raw_sev_sums) - 1))),
                         "direct_mean": float(np.mean(raw_dir_sums))},
        "quality_note": "accuracy on <=10 items is an integration check, not evidence; macro-F1 not reported at this n",
        "failures": failures, "n_failed": len(failures),
        "quality": results, "calls": meter.log,
    }
    out = ROOT / "runs" / f"pilot_{args.stage}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "calls"}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
