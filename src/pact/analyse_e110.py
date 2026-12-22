"""Corrected analysis for E110 (replaces `python -m pact.replicate_e110 analyse`).

  python -m pact.analyse_e110

Deviation from the frozen code, recorded before any E110 result was seen (2026-12-23): the preregistration
specifies a scenario-group bootstrap, but replicate_e110.cmd_analyse passed example IDs to
group_bootstrap_diff, which resamples whatever labels it is given. The 370 items fall in 152 groups, so the
frozen code would resample items as if independent. This module passes each item's scenario group instead.
Everything else is unchanged: same frozen items, order, prompts, cached outputs, policies, decision rule and
confirmation rule. replicate_e110.py itself is untouched, because the preregistration fixes its hash.
Added as secondary results: single runs X1 and X2 against B0, since the primary contrast changes both the
prompt and the number of calls (two averaged runs versus one).
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import boundary as B
from . import calls
from . import decision as D
from . import examples_exp as X
from . import replicate_e110 as R
from .data import ROOT
from .labels import INTERVENTIONS
from .metrics import group_bootstrap_diff, per_class_f1
from .pilot_analysis import parse_outputs


def contrasts(groups, gold, pred, a, b, n=5000, nv=2000):
    """X - Y on the base policy and on the mean of the variants, resampling scenario groups."""
    base = group_bootstrap_diff(groups, lambda i: D.f1_idx(gold[0][i], pred[a][0][i]) - D.f1_idx(gold[0][i], pred[b][0][i]), n=n)
    var = group_bootstrap_diff(groups, lambda i: float(np.mean([D.f1_idx(g[i], x[i]) - D.f1_idx(g[i], y[i]) for g, x, y in
                                                                zip(gold[1:], pred[a][1:], pred[b][1:])])), n=nv)
    return base, var


def main():
    items, bank, pols, js, nb, c = R._load()
    if any(not calls.path(c, j).exists() for j in js):
        raise SystemExit("incomplete: no interim analysis")
    out = lambda f: parse_outputs([calls.cached(c, f(i, e)) for i, e in enumerate(items)])[0]
    m = {"B0": out(lambda i, e: R.b0_job(e)), "X1": out(lambda i, e: X.examples_job(e, nb[i], 1, R.TAG)),
         "X2": out(lambda i, e: X.examples_job(e, nb[i], 2, R.TAG))}
    m["X"] = tuple((a + b) / 2 for a, b in zip(m["X1"], m["X2"]))
    states = {k: B.decode(v) for k, v in m.items()}
    ix = INTERVENTIONS.index
    gs = [(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers)) for e in items]
    lab = lambda p, st: np.array([ix(p.decide(*s)[0]) for s in st])
    gold = [lab(p, gs) for p in pols]
    pred = {k: [lab(p, st) for p in pols] for k, st in states.items()}
    groups = [e.scenario_group for e in items]
    names = [INTERVENTIONS[i] for i in gold[0]]

    def summ(k):
        g, p, st = gold[0], pred[k][0], states[k]
        v = list(zip(gold[1:], pred[k][1:]))
        jac = lambda n: float(np.mean([len(x[n] & y[n]) / len(x[n] | y[n]) for x, y in zip(st, gs)]))
        return {"macro_f1": D.f1_idx(g, p), "accuracy": float((g == p).mean()), "under": D.under_intervention_rate(g, p),
                "over": D.over_intervention_rate(g, p), "per_class_f1": per_class_f1(names, [INTERVENTIONS[i] for i in p]),
                "block_to_proceed": int(((g == ix("Abstain / Block")) & (p == ix("Proceed"))).sum()),
                "severity_acc": float(np.mean([x[0] == y[0] for x, y in zip(st, gs)])), "domain_jaccard": jac(1),
                "driver_jaccard": jac(2),
                "variants": {"macro_f1": float(np.mean([D.f1_idx(a, b) for a, b in v])),
                             "under": float(np.mean([D.under_intervention_rate(a, b) for a, b in v]))}}

    s = {k: summ(k) for k in m}
    boot = {f"{a} - B0": contrasts(groups, gold, pred, a, "B0") for a in ("X", "X1", "X2")}
    prim = boot["X - B0"][0]
    confirmed = (s["X"]["macro_f1"] - s["B0"]["macro_f1"] >= R.MIN_GAIN and
                 s["X"]["variants"]["macro_f1"] - s["B0"]["variants"]["macro_f1"] >= R.MIN_GAIN and
                 prim[1] > 0 and s["X"]["under"] <= s["B0"]["under"])
    res = {"experiment": "E110-examples-replication", "analysis": "src/pact/analyse_e110.py (scenario-group bootstrap)",
           "deviation": __doc__.split("\n\n")[1], "n": len(items), "n_groups": len(set(groups)), "calls": len(js),
           "notional_usd": sum(calls.cached(c, j)["_usage"]["notional_usd"] for j in js), "scores": s,
           "bootstrap_point_lo_hi": {"PRIMARY X - B0": prim, "variants X - B0": boot["X - B0"][1],
                                     **{f"{k} (single run)": v[0] for k, v in boot.items() if k != "X - B0"},
                                     **{f"variants {k} (single run)": v[1] for k, v in boot.items() if k != "X - B0"}},
           "run_to_run_intervention_disagreement_X": float((pred["X1"][0] != pred["X2"][0]).mean()),
           "confirmed": confirmed, "item_ids": [e.example_id for e in items], "groups": groups, "gold": names,
           "predictions": {k: [INTERVENTIONS[i] for i in p[0]] for k, p in pred.items()}}
    path = ROOT / "runs" / f"replicate_e110_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    for k, v in s.items():
        print(k, {q: round(v[q], 3) for q in ("macro_f1", "under", "over", "severity_acc")}, "variants",
              round(v["variants"]["macro_f1"], 3), "approval", round(v["per_class_f1"].get("Request Human Approval", 0), 2),
              "block->proceed", v["block_to_proceed"])
    for k, v in res["bootstrap_point_lo_hi"].items():
        print(k, [round(x, 3) for x in v])
    print("confirmed", confirmed, "\nwrote", path)


if __name__ == "__main__":
    main()
