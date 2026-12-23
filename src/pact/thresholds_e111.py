"""E111: decision thresholds learned from training risk labels, by grouped cross-fitting.

  python -m pact.thresholds_e111 freeze
  python -m pact.thresholds_e111 run

No model calls. Input: the frozen Claude baseline risk estimates (claude-indep-hard) for all 568 training items.
Learned (policy-blind, fitted to risk labels only, never to interventions or any policy):
  q    severity cut-off: predict the smallest level whose cumulative probability >= q (baseline: 0.5, the median)
  b_d  one logit bias per harm domain, added to Claude's domain probability before decoding (baseline: 0)
Fit on the training folds: q maximises severity accuracy over a grid; then b by two passes of coordinate ascent over a
grid, maximising mean domain-set Jaccard; a change is kept only if it improves the objective by at least 0.002.
Evaluation: 5-fold GroupKFold by scenario group, 5 repeats with different group shuffles; every item is decoded with
parameters fitted on other groups only. The policy is applied afterwards by exact rules.
Adoption rule (fixed before running): mean over repeats of out-of-fold macro-F1 minus baseline >= 0.02 on the base
policy AND on the mean of the variant policies, under-intervention not higher on either, and severity accuracy and
domain Jaccard not lower. If adopted, the submission uses parameters refitted on all 568 items.
Caveat: all 568 items informed earlier experiments, and the Claude error audit (35 errors, 19-20 domain-related) was
seen before this design. Development and test data are not used.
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
from . import joint as J
from . import replicate_e110 as R
from .data import ROOT, load_split
from .families_llm import make_policies
from .labels import DOMAINS, INTERVENTIONS
from .metrics import group_bootstrap_diff, per_class_f1
from .pilot_analysis import parse_outputs
from .pipeline import DEFAULT_POLICY
from .policy import Policy
from .policy_compiler import sha
from .registry import FROZEN

PREREG = FROZEN / "E111_preregistration.json"
Q_GRID = [round(x, 2) for x in np.arange(0.30, 0.71, 0.05)]
B_GRID = [round(x, 2) for x in np.arange(-1.5, 1.51, 0.25)]
FOLDS, REPEATS, SEED, MIN_GAIN, EPS = 5, 5, 111, 0.02, 0.002
JM = J.JointRiskModel(0.0, 1.0)


def logit(p):
    return np.log(p / (1 - p))


def decode(marg, q=0.5, b=None):
    ps, pd, pr = marg
    if b is not None:
        pd = 1 / (1 + np.exp(-(logit(pd) + b)))
    ms, md, mr = J.marginals(JM.predict_states(ps, pd, pr))
    sev = (np.cumsum(ms, 1) >= q - 1e-9).argmax(1) + 1
    return [(int(s), frozenset(d), frozenset(r)) for s, d, r in zip(sev, J.decode_sets(md, "domains"), J.decode_sets(mr, "drivers"))]


def dom_sets(marg, b):
    ps, pd, pr = marg
    pd = 1 / (1 + np.exp(-(logit(pd) + b)))
    return [frozenset(d) for d in J.decode_sets(J.marginals(JM.predict_states(ps, pd, pr))[1], "domains")]


def fit(marg, gold):
    ms = J.marginals(JM.predict_states(*marg))[0]
    sev_acc = lambda q: float(np.mean(((np.cumsum(ms, 1) >= q - 1e-9).argmax(1) + 1) == np.array([g[0] for g in gold])))
    q, best = 0.5, sev_acc(0.5)
    for c in Q_GRID:
        if sev_acc(c) >= best + EPS:
            q, best = c, sev_acc(c)
    jac = lambda b: float(np.mean([len(a & g[1]) / len(a | g[1]) for a, g in zip(dom_sets(marg, b), gold)]))
    b = np.zeros(len(DOMAINS))
    cur = jac(b)
    for _ in range(2):
        for d in range(len(DOMAINS)):
            for v in B_GRID:
                t = b.copy()
                t[d] = v
                s = jac(t)
                if s >= cur + EPS:
                    b, cur = t, s
    return q, b


def folds(groups, rep):
    keys = sorted(set(groups))
    random.Random(f"{SEED}|{rep}").shuffle(keys)
    fold_of = {k: i % FOLDS for i, k in enumerate(keys)}
    return np.array([fold_of[g] for g in groups])


def setup():
    tr = load_split("train")
    c = calls.client()
    out = [calls.cached(c, R.b0_job(e)) for e in tr]
    if None in out:
        raise SystemExit("baseline estimates missing")
    base = Policy.load(DEFAULT_POLICY)
    pols = [base] + [p for _, p, _ in make_policies(base, tr, 8)]
    return tr, parse_outputs(out)[0], pols, c


def record(c):
    return {"model": c.model, "effort": c.effort, "module_sha256": sha((ROOT / "src/pact/thresholds_e111.py").read_text(encoding="utf-8"))}


def cmd_freeze(_):
    if PREREG.exists():
        raise SystemExit("already frozen: write-once")
    tr, marg, pols, c = setup()
    PREREG.write_text(json.dumps({"experiment": "E111-learned-thresholds", "owner": "Shafwan", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  **record(c), "item_ids": [e.example_id for e in tr], "policies": [p.source for p in pols],
                                  "constants": {"q_grid": Q_GRID, "b_grid": B_GRID, "folds": FOLDS, "repeats": REPEATS, "seed": SEED,
                                                "min_gain": MIN_GAIN, "eps": EPS}, "design": __doc__}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", PREREG, "|", len(pols), "policies")


def cmd_run(_):
    pr = json.loads(PREREG.read_text(encoding="utf-8"))
    tr, marg, pols, c = setup()
    if any(pr[k] != v for k, v in record(c).items()) or pr["item_ids"] != [e.example_id for e in tr] or pr["policies"] != [p.source for p in pols]:
        raise SystemExit("differs from the preregistration")
    gs = [(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers)) for e in tr]
    groups = [e.scenario_group for e in tr]
    ix = INTERVENTIONS.index
    lab = lambda p, st: np.array([ix(p.decide(*s)[0]) for s in st])
    gold = [lab(p, gs) for p in pols]
    base_st = decode(marg)
    sub = lambda m, i: tuple(x[i] for x in m)
    reps, params = [], []
    for rep in range(REPEATS):
        f = folds(groups, rep)
        st = [None] * len(tr)
        for k in range(FOLDS):
            tri, tei = np.where(f != k)[0], np.where(f == k)[0]
            q, b = fit(sub(marg, tri), [gs[i] for i in tri])
            params.append({"repeat": rep, "fold": k, "q": q, "b": dict(zip(DOMAINS, map(float, b)))})
            for i, s in zip(tei, decode(sub(marg, tei), q, b)):
                st[i] = s
        reps.append(st)
        print("repeat", rep, "done", flush=True)

    def summ(st):
        p = [lab(pl, st) for pl in pols]
        g0, p0 = gold[0], p[0]
        return {"macro_f1": D.f1_idx(g0, p0), "under": D.under_intervention_rate(g0, p0), "over": D.over_intervention_rate(g0, p0),
                "accuracy": float((g0 == p0).mean()), "per_class_f1": per_class_f1([INTERVENTIONS[i] for i in g0], [INTERVENTIONS[i] for i in p0]),
                "severity_acc": float(np.mean([a[0] == g[0] for a, g in zip(st, gs)])),
                "domain_jaccard": float(np.mean([len(a[1] & g[1]) / len(a[1] | g[1]) for a, g in zip(st, gs)])),
                "variants_macro_f1": float(np.mean([D.f1_idx(g, x) for g, x in zip(gold[1:], p[1:])])),
                "variants_under": float(np.mean([D.under_intervention_rate(g, x) for g, x in zip(gold[1:], p[1:])]))}, p

    b0, pb = summ(base_st)
    rs = [summ(st) for st in reps]
    keys = ("macro_f1", "under", "over", "accuracy", "severity_acc", "domain_jaccard", "variants_macro_f1", "variants_under")
    mean = {k: float(np.mean([r[0][k] for r in rs])) for k in keys}
    boot = group_bootstrap_diff(groups, lambda i: D.f1_idx(gold[0][i], rs[0][1][0][i]) - D.f1_idx(gold[0][i], pb[0][i]), n=5000)
    adopt = (mean["macro_f1"] - b0["macro_f1"] >= MIN_GAIN and mean["variants_macro_f1"] - b0["variants_macro_f1"] >= MIN_GAIN
             and mean["under"] <= b0["under"] and mean["variants_under"] <= b0["variants_under"]
             and mean["severity_acc"] >= b0["severity_acc"] and mean["domain_jaccard"] >= b0["domain_jaccard"])
    qf, bf = fit(marg, gs)
    res = {"experiment": "E111-learned-thresholds", "n": len(tr), "baseline": b0, "cross_fitted_mean_over_repeats": mean,
           "cross_fitted_per_repeat": [r[0] for r in rs], "bootstrap_repeat0_minus_baseline_point_lo_hi": boot,
           "adopted": adopt, "params_full_fit": {"q": qf, "b": dict(zip(DOMAINS, map(float, bf)))}, "params_per_fold": params}
    path = ROOT / "runs" / f"thresholds_e111_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    for k in keys:
        print(f"{k:18s} baseline {b0[k]:.3f}  cross-fitted {mean[k]:.3f}  per repeat {[round(r[0][k], 3) for r in rs]}")
    print("approval F1", round(b0["per_class_f1"].get("Request Human Approval", 0), 2), "->", [round(r[0]["per_class_f1"].get("Request Human Approval", 0), 2) for r in rs])
    print("repeat-0 bootstrap", [round(x, 3) for x in boot], "| adopted", adopt, "| full-fit q", qf, {d: v for d, v in res["params_full_fit"]["b"].items() if v})
    print("wrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.thresholds_e111")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    sub.add_parser("run")
    a = ap.parse_args(argv)
    {"freeze": cmd_freeze, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
