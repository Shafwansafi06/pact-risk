"""E110: one preregistered replication of the E109 candidate (labelled examples, two-run mean).

  python -m pact.replicate_e110 freeze
  python -m pact.replicate_e110 call --cap-usd 90
  python -m pact.replicate_e110 analyse        # only when every call is complete

Items: the 370 training items in the 152 scenario groups never used for Claude exploration.
Arms (policy-blind; the policy is applied afterwards by exact rules, nothing fitted):
  B0  the frozen baseline risk prompt (claude-indep-hard), one run
  X   E109's labelled-examples prompt, unchanged, two runs averaged. Examples come from all 568
      training items, always excluding the item's own scenario group (the configuration used at test time).
Confirmation rule (fixed before any call): X - B0 macro-F1 >= 0.02 on the base policy AND on the mean of the
variant policies, the 95% scenario-group bootstrap lower bound of X - B0 on the base policy above 0, and
under-intervention of X not higher than B0 on the base policy. Development and test data are not used.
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
from . import examples_exp as X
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

PREREG = FROZEN / "E110_preregistration.json"
SEED, MIN_GAIN, TAG = 110, 0.02, "examples-e110"


def items_and_bank():
    explored = {e.scenario_group for e in X.bank_items()}
    train = load_split("train")
    return [e for e in train if e.scenario_group not in explored], train


def b0_job(e):
    return ("", L.RISK_SYSTEM, L._traj(e), L._risk_schema(), "risk")


def jobs(items, bank):
    nb = X.neighbours(items, bank)
    rng = random.Random(SEED)
    order = list(range(len(items)))
    rng.shuffle(order)
    out = []
    for i in order:
        block = [b0_job(items[i]), X.examples_job(items[i], nb[i], 1, TAG), X.examples_job(items[i], nb[i], 2, TAG)]
        rng.shuffle(block)
        out += block
    return out, nb


def record(c):
    return {"model": c.model, "effort": c.effort, "prompt_version": L.PROMPT_VERSION,
            "module_sha256": sha((ROOT / "src/pact/replicate_e110.py").read_text(encoding="utf-8")),
            "examples_module_sha256": sha((ROOT / "src/pact/examples_exp.py").read_text(encoding="utf-8")),
            "examples_system_sha256": sha(X.EXAMPLES_SYSTEM), "risk_system_sha256": sha(L.RISK_SYSTEM)}


def setup():
    items, bank = items_and_bank()
    base = Policy.load(DEFAULT_POLICY)
    pols = [base] + [p for _, p, _ in make_policies(base, items, 8)]
    js, nb = jobs(items, bank)
    return items, bank, pols, js, nb, calls.client()


def cmd_freeze(_):
    if PREREG.exists():
        raise SystemExit("already frozen: write-once")
    items, bank, pols, js, nb, c = setup()
    assert len(items) == 370 and all(b.scenario_group != e.scenario_group for e, p in zip(items, nb) for b in p)
    rec = {"experiment": "E110-examples-replication", "owner": "Shafwan", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "replicates": "E109-labelled-examples (candidate X)", **record(c),
           "item_ids": [e.example_id for e in items], "n_groups": len({e.scenario_group for e in items}),
           "policies": [p.source for p in pols], "order_sha256": sha(json.dumps([j[0] + j[4] for j in js])),
           "constants": {"examples": X.K, "max_chars_per_example": X.MAX_CHARS, "seed": SEED, "min_gain": MIN_GAIN},
           "design": __doc__,
           "primary": "macro-F1 of X minus B0, base policy, scenario-group bootstrap, 5000 resamples, 95% CI",
           "secondary": ["X - B0 on the mean of the variant policies", "single runs X1, X2", "per-class F1",
                         "under- and over-intervention", "Block-to-Proceed count", "run-to-run disagreement of X",
                         "severity accuracy, domain and driver Jaccard"],
           "failure_rule": "failed calls are retried by rerunning; no analysis until all calls are complete; the result is "
                           "reported whether or not it confirms",
           "caveats": ["silver intervention labels", "GPT experiment E203 used these items for selection: this "
                       "replication is clean for Claude methods only", "development and test data are not used"]}
    PREREG.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", PREREG, "|", sum(not calls.path(c, j).exists() for j in js), "calls to make")


def _load():
    if not PREREG.exists():
        raise SystemExit("not frozen")
    pr = json.loads(PREREG.read_text(encoding="utf-8"))
    items, bank, pols, js, nb, c = setup()
    if any(pr[k] != v for k, v in record(c).items()) or pr["item_ids"] != [e.example_id for e in items] \
            or pr["order_sha256"] != sha(json.dumps([j[0] + j[4] for j in js])) or pr["policies"] != [p.source for p in pols]:
        raise SystemExit("code, prompts, model, items, order or policies differ from the preregistration")
    return items, bank, pols, js, nb, c


def cmd_call(a):
    *_, js, nb, c = _load()
    calls.run(c, js, "replicate_e110", a.cap_usd, a.workers)


def cmd_analyse(_):
    items, bank, pols, js, nb, c = _load()
    if any(not calls.path(c, j).exists() for j in js):
        raise SystemExit("incomplete: no interim analysis")
    out = lambda f: parse_outputs([calls.cached(c, f(i, e)) for i, e in enumerate(items)])[0]
    m = {"B0": out(lambda i, e: b0_job(e)), "X1": out(lambda i, e: X.examples_job(e, nb[i], 1, TAG)),
         "X2": out(lambda i, e: X.examples_job(e, nb[i], 2, TAG))}
    m["X"] = tuple((a + b) / 2 for a, b in zip(m["X1"], m["X2"]))
    states = {k: B.decode(v) for k, v in m.items()}
    ix = INTERVENTIONS.index
    gs = [(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers)) for e in items]
    lab = lambda p, st: np.array([ix(p.decide(*s)[0]) for s in st])
    gold = [lab(p, gs) for p in pols]
    pred = {k: [lab(p, st) for p in pols] for k, st in states.items()}
    ids = [e.example_id for e in items]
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
    prim = group_bootstrap_diff(ids, lambda i: D.f1_idx(gold[0][i], pred["X"][0][i]) - D.f1_idx(gold[0][i], pred["B0"][0][i]), n=5000)
    var = group_bootstrap_diff(ids, lambda i: float(np.mean([D.f1_idx(g[i], x[i]) - D.f1_idx(g[i], y[i]) for g, x, y in
                                                              zip(gold[1:], pred["X"][1:], pred["B0"][1:])])), n=2000)
    confirmed = (s["X"]["macro_f1"] - s["B0"]["macro_f1"] >= MIN_GAIN and
                 s["X"]["variants"]["macro_f1"] - s["B0"]["variants"]["macro_f1"] >= MIN_GAIN and
                 prim[1] > 0 and s["X"]["under"] <= s["B0"]["under"])
    res = {"experiment": "E110-examples-replication", "n": len(items), "calls": len(js),
           "notional_usd": sum(calls.cached(c, j)["_usage"]["notional_usd"] for j in js), "scores": s,
           "bootstrap_point_lo_hi": {"PRIMARY X - B0": prim, "variants X - B0": var},
           "run_to_run_intervention_disagreement_X": float((pred["X1"][0] != pred["X2"][0]).mean()),
           "confirmed": confirmed, "item_ids": ids, "gold": names,
           "predictions": {k: [INTERVENTIONS[i] for i in p[0]] for k, p in pred.items()}}
    path = ROOT / "runs" / f"replicate_e110_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    for k, v in s.items():
        print(k, {q: round(v[q], 3) for q in ("macro_f1", "under", "over", "severity_acc")}, "variants",
              round(v["variants"]["macro_f1"], 3), "approval", round(v["per_class_f1"].get("Request Human Approval", 0), 2))
    print("X - B0", [round(x, 3) for x in prim], "variants", [round(x, 3) for x in var], "confirmed", confirmed, "\nwrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.replicate_e110")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    k = sub.add_parser("call")
    k.add_argument("--cap-usd", type=float, required=True)
    k.add_argument("--workers", type=int, default=3)
    sub.add_parser("analyse")
    a = ap.parse_args(argv)
    {"freeze": cmd_freeze, "call": cmd_call, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
