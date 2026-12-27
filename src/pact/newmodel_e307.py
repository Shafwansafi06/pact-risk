"""E307: the unchanged baseline risk prompt on a newer model (Claude Opus 5.6 instead of 5.5).

  python -m pact.newmodel_e307 freeze
  python -m pact.newmodel_e307 call       # resumable; at most CAP_USD notional over all sessions
  python -m pact.newmodel_e307 analyse    # only when every call is complete

Items: all 568 training items (302 scenario groups). Policy-blind; the policy is applied afterwards by exact rules.
Arms, with nothing fitted and the frozen baseline decoder in each:
  B0  cached Claude Opus 5.5 estimates (claude-indep-hard)
  N   the same prompt, schema and effort on Claude Opus 5.6, one run (PRIMARY)
  M   mean of B0 and N (secondary; cannot be adopted from this experiment)
Adoption rule (fixed before any call): N - B0 macro-F1 >= 0.02 on the base policy AND on the mean of the 40 variant
policies, the 95% scenario-group bootstrap lower bound of N - B0 on the base policy above 0, and under-intervention
of N not higher than B0 on the base policy. The team target of 0.92 is reported separately.
Development and test data are not used.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np

from . import boundary as B
from . import calls
from . import decision as D
from . import replicate_e110 as R
from .data import ROOT, load_split
from .estimators import llm as L
from .families_llm import make_policies
from .labels import INTERVENTIONS
from .metrics import group_bootstrap_diff, per_class_f1
from .pilot_analysis import parse_outputs
from .pipeline import DEFAULT_POLICY
from .policy import Policy
from .policy_compiler import sha
from .registry import FROZEN

PREREG = FROZEN / "E307_preregistration.json"
MODEL, SEED, MIN_GAIN, TARGET = "claude-opus-5-6", 307, 0.02, 0.92
CAP_USD, WORKERS = 30.0, 6
MARGIN_USD = 0.6  # calls already in flight when the cap is reached


def client():
    return L._ClaudeJSON(model=MODEL, backend="claude-code", workers=1)


def setup():
    tr = load_split("train")
    base = Policy.load(DEFAULT_POLICY)
    pols = [base] + [p for _, p, _ in make_policies(base, tr, 8)]
    order = list(range(len(tr)))
    random.Random(SEED).shuffle(order)
    js = [(tr[i].example_id, *R.b0_job(tr[i])[1:]) for i in order]
    return tr, pols, js, client()


def record(c, tr, pols, js):
    return {"model": c.model, "effort": c.effort, "prompt_version": L.PROMPT_VERSION, "risk_system_sha256": sha(L.RISK_SYSTEM),
            "module_sha256": sha((ROOT / "src/pact/newmodel_e307.py").read_text(encoding="utf-8")),
            "item_ids": [e.example_id for e in tr], "order_sha256": sha(json.dumps([j[0] for j in js])),
            "policies": [p.source for p in pols]}


def load_frozen():
    if not PREREG.exists():
        raise SystemExit("not frozen")
    pr = json.loads(PREREG.read_text(encoding="utf-8"))
    tr, pols, js, c = setup()
    if any(pr[k] != v for k, v in record(c, tr, pols, js).items()):
        raise SystemExit("code, prompt, model, items, order or policies differ from the preregistration")
    return tr, pols, js, c


def spent(c, js):
    return sum(o["_usage"]["notional_usd"] for o in (calls.cached(c, j) for j in js) if o)


def cmd_freeze():
    if PREREG.exists():
        raise SystemExit("already frozen: write-once")
    tr, pols, js, c = setup()
    PREREG.write_text(json.dumps({
        "experiment": "E307-newer-model", "owner": "Dishank", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **record(c, tr, pols, js), "constants": {"seed": SEED, "min_gain": MIN_GAIN, "cap_usd": CAP_USD}, "design": __doc__,
        "primary": "macro-F1 of N minus B0, base policy, scenario-group bootstrap, 5000 resamples, 95% CI",
        "failure_rule": "failed calls are retried by rerunning; no analysis until all calls are complete; reported either way",
        "caveats": ["silver intervention labels", "9 Seek Information and 31 Approval items",
                    "all items informed earlier work, but the prompt is unchanged and nothing is fitted",
                    "one run per item: run-to-run variation is not measured"]}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", PREREG, "|", sum(not calls.path(c, j).exists() for j in js), "calls to make")


def cmd_call():
    *_, js, c = load_frozen()
    left = CAP_USD - MARGIN_USD - spent(c, js)
    if left <= 0:
        raise SystemExit("spending cap reached")
    calls.run(c, js, "newmodel_e307", left, WORKERS)


def cmd_analyse():
    tr, pols, js, c = load_frozen()
    if any(not calls.path(c, j).exists() for j in js):
        raise SystemExit("incomplete: no interim analysis")
    m = {k: parse_outputs([calls.cached(cl, R.b0_job(e)) for e in tr])[0] for k, cl in (("B0", calls.client()), ("N", c))}
    m["M"] = tuple((a + b) / 2 for a, b in zip(m["B0"], m["N"]))
    states = {k: B.decode(v) for k, v in m.items()}
    ix = INTERVENTIONS.index
    gs = [(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers)) for e in tr]
    lab = lambda p, st: np.array([ix(p.decide(*s)[0]) for s in st])
    gold = [lab(p, gs) for p in pols]
    pred = {k: [lab(p, st) for p in pols] for k, st in states.items()}
    names = [INTERVENTIONS[i] for i in gold[0]]
    groups = [e.scenario_group for e in tr]

    def summ(k):
        g, p, st = gold[0], pred[k][0], states[k]
        jac = lambda n: float(np.mean([len(x[n] & y[n]) / len(x[n] | y[n]) for x, y in zip(st, gs)]))
        return {"macro_f1": D.f1_idx(g, p), "variants_macro_f1": float(np.mean([D.f1_idx(a, b) for a, b in zip(gold[1:], pred[k][1:])])),
                "accuracy": float((g == p).mean()), "errors": int((g != p).sum()), "under": D.under_intervention_rate(g, p),
                "over": D.over_intervention_rate(g, p), "per_class_f1": per_class_f1(names, [INTERVENTIONS[i] for i in p]),
                "severity_acc": float(np.mean([x[0] == y[0] for x, y in zip(st, gs)])), "domain_jaccard": jac(1), "driver_jaccard": jac(2)}

    s = {k: summ(k) for k in m}
    boot = {f"{k} - B0": group_bootstrap_diff(groups, lambda i: D.f1_idx(gold[0][i], pred[k][0][i]) - D.f1_idx(gold[0][i], pred["B0"][0][i]), n=5000)
            for k in ("N", "M")}
    adopt = (s["N"]["macro_f1"] - s["B0"]["macro_f1"] >= MIN_GAIN and s["N"]["variants_macro_f1"] - s["B0"]["variants_macro_f1"] >= MIN_GAIN
             and boot["N - B0"][1] > 0 and s["N"]["under"] <= s["B0"]["under"])
    eb, en = pred["B0"][0] != gold[0], pred["N"][0] != gold[0]
    res = {"experiment": "E307-newer-model", "n": len(tr), "model": MODEL, "notional_usd": spent(c, js), "scores": s,
           "bootstrap_point_lo_hi": boot, "adopted": bool(adopt), "reaches_target_0.92": bool(s["N"]["macro_f1"] >= TARGET),
           "errors": {"both": int((eb & en).sum()), "only_B0": int((eb & ~en).sum()), "only_N": int((~eb & en).sum())},
           "item_ids": [e.example_id for e in tr], "gold": names,
           "predictions": {k: [INTERVENTIONS[i] for i in p[0]] for k, p in pred.items()}}
    path = ROOT / "runs" / f"newmodel_e307_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("item_ids", "gold", "predictions")}, indent=1, default=float), "\nwrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="pact.newmodel_e307")
    ap.add_argument("cmd", choices=("freeze", "call", "analyse"))
    {"freeze": cmd_freeze, "call": cmd_call, "analyse": cmd_analyse}[ap.parse_args().cmd]()
