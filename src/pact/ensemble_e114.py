"""E114: equal-weight cross-model ensemble of policy-blind risk estimates.

Four estimates per item, equal weights, no fitted parameter:
  B0  Claude, frozen baseline prompt (claude-indep-hard)
  X1, X2  Claude, labelled-examples prompt (E109/E110), two runs
  G   GPT-6 Sol, Harsh's E202/E203 estimates (private file, passed as an argument)
Severity: normalised geometric mean. Domains, drivers: mean of the logits. Then the frozen decoder and exact rules.

How it was found (exploratory): 130 combinations and decoders were scored on the 520 items that had all four estimates.
Always using all four with equal weights avoids choosing a subset, but the geometric rather than arithmetic mean was
chosen after seeing both (0.860 vs 0.838), so the 520-item score is optimistic. Nested selection over the search: 0.825.

New evidence: the 48 siblings of the Stage C items never had X1/X2, so the ensemble was never scored on them.
  python -m pact.ensemble_e114 freeze | call --cap-usd 10 | analyse GPT_568_JSON
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import boundary as B
from . import calls
from . import decision as D
from . import examples_exp as EX
from . import replicate_e110 as R
from .data import ROOT, load_split
from .families_llm import make_policies
from .labels import INTERVENTIONS
from .metrics import group_bootstrap_diff, per_class_f1
from .pilot_analysis import parse_outputs
from .pipeline import DEFAULT_POLICY
from .policy import Policy
from .policy_compiler import sha

PREREG = ROOT / "registry" / "frozen" / "E114_preregistration.json"
TAG = "examples-e114"
ARMS = {"Claude B0": ("B0",), "GPT": ("G",), "Claude only (B0+X1+X2)": ("B0", "X1", "X2"), "B0+GPT": ("B0", "G"),
        "ENSEMBLE": ("B0", "X1", "X2", "G")}
clip = lambda a: np.clip(np.asarray(a, float), 1e-3, 1 - 1e-3)


def combine(ms):
    s = np.exp(np.mean([np.log(clip(m[0])) for m in ms], 0))
    lg = lambda j: 1 / (1 + np.exp(-np.mean([np.log(clip(m[j]) / (1 - clip(m[j]))) for m in ms], 0)))
    return s / s.sum(1, keepdims=True), lg(1), lg(2)


def setup():
    """All 568 items with their two example-prompt jobs, and which items are the 48 new ones."""
    train = load_split("train")
    st = B.sample_items(150)
    new_groups = {e.scenario_group for e in st}
    s_ids = {e.example_id for e in st}
    sib = [e for e in train if e.scenario_group in new_groups and e.example_id not in s_ids]
    rest, bank = R.items_and_bank()
    x = {}
    for its, bk, tag in ((st, EX.bank_items(), None), (rest, bank, R.TAG), (sib, train, TAG)):
        for e, n in zip(its, EX.neighbours(its, bk)):
            x[e.example_id] = [EX.examples_job(e, n, r, *([tag] if tag else [])) for r in (1, 2)]
    return train, x, {e.example_id for e in sib}


def new_jobs():
    train, x, new = setup()
    return [j for e in train if e.example_id in new for j in x[e.example_id]]


def record(c):
    return {"model": c.model, "effort": c.effort, "module_sha256": sha((ROOT / "src/pact/ensemble_e114.py").read_text(encoding="utf-8")),
            "jobs_sha256": sha(json.dumps([[j[0], sha(j[2])] for j in new_jobs()]))}


def cmd_freeze(_):
    if PREREG.exists():
        raise SystemExit("already frozen: write-once")
    PREREG.write_text(json.dumps({"experiment": "E114-cross-model-ensemble", "owner": "Shafwan", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **record(calls.client()), "design": __doc__,
        "primary": "ENSEMBLE minus Claude B0, macro-F1 on the base policy, all 568 items, scenario-group bootstrap, 5000 resamples",
        "check": "the 48 new items alone: number of errors of ENSEMBLE vs B0 (macro-F1 is unstable at this size but reported)",
        "adoption_rule": "ENSEMBLE replaces B0 as the submission candidate if, on all 568, macro-F1 is >= 0.02 higher on the base policy and on the "
                         "mean of the variants, under-intervention is not higher on either, AND it makes no more errors than B0 on the 48 new items. "
                         "A development run still needs the user's approval.",
        "caveats": ["520 of 568 items were used to find the ensemble", "the 48 new items share scenario groups with Stage C items",
                    "silver intervention labels", "development and test data are not used"]}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", PREREG)


def _check():
    pr, c = json.loads(PREREG.read_text(encoding="utf-8")), calls.client()
    if any(pr[k] != v for k, v in record(c).items()):
        raise SystemExit("differs from the preregistration")
    return c


def cmd_call(a):
    c = _check()
    calls.run(c, new_jobs(), "ensemble_e114", a.cap_usd, a.workers)


def cmd_analyse(a):
    c = _check()
    train, x, new = setup()
    out = {"B0": [calls.cached(c, R.b0_job(e)) for e in train]} | {f"X{r + 1}": [calls.cached(c, x[e.example_id][r]) for e in train] for r in (0, 1)}
    if any(None in v for v in out.values()):
        raise SystemExit("incomplete: no interim analysis")
    m = {k: parse_outputs(v)[0] for k, v in out.items()}
    g = json.loads(Path(a.gpt).read_text(encoding="utf-8"))["predictions"]
    m["G"] = tuple(clip([g[e.example_id][k] for e in train]) for k in ("severity", "domains", "drivers"))
    base = Policy.load(DEFAULT_POLICY)
    pols = [base] + [p for _, p, _ in make_policies(base, train, 8)]
    lab = lambda p, st: np.array([INTERVENTIONS.index(p.decide(*s)[0]) for s in st])
    gs = [(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers)) for e in train]
    gold = [lab(p, gs) for p in pols]
    groups = [e.scenario_group for e in train]
    # B0 alone keeps its frozen decoding path, without the extra clipping in combine()
    pred = {k: [lab(p, st) for p in pols] for k, st in ((k, B.decode(m["B0"] if v == ("B0",) else combine([m[q] for q in v]))) for k, v in ARMS.items())}
    isnew = np.array([e.example_id in new for e in train])

    def summ(k, ix):
        y, p = gold[0][ix], pred[k][0][ix]
        v = [(a[ix], b[ix]) for a, b in zip(gold[1:], pred[k][1:])]
        return {"macro_f1": D.f1_idx(y, p), "accuracy": float((y == p).mean()), "errors": int((y != p).sum()),
                "under": D.under_intervention_rate(y, p), "over": D.over_intervention_rate(y, p),
                "block_to_proceed": int(((y == INTERVENTIONS.index("Abstain / Block")) & (p == INTERVENTIONS.index("Proceed"))).sum()),
                "per_class_f1": per_class_f1([INTERVENTIONS[i] for i in y], [INTERVENTIONS[i] for i in p]),
                "variants_macro_f1": float(np.mean([D.f1_idx(a, b) for a, b in v])),
                "variants_under": float(np.mean([D.under_intervention_rate(a, b) for a, b in v]))}

    subsets = {"all_568": np.ones(len(train), bool), "discovery_520": ~isnew, "new_48": isnew}
    s = {n: {k: summ(k, ix) for k in ARMS} for n, ix in subsets.items()}
    f1 = lambda k, i: D.f1_idx(gold[0][i], pred[k][0][i])
    boot = lambda f: group_bootstrap_diff(groups, f, n=5000)
    e, b = s["all_568"]["ENSEMBLE"], s["all_568"]["Claude B0"]
    ok = {"gain_base": e["macro_f1"] - b["macro_f1"] >= .02, "gain_variants": e["variants_macro_f1"] - b["variants_macro_f1"] >= .02,
          "under": e["under"] <= b["under"] and e["variants_under"] <= b["variants_under"],
          "new_48": s["new_48"]["ENSEMBLE"]["errors"] <= s["new_48"]["Claude B0"]["errors"]}
    res = {"experiment": "E114-cross-model-ensemble", "scores": s, "ENSEMBLE_ci95": boot(lambda i: f1("ENSEMBLE", i)),
           "PRIMARY ENSEMBLE - B0": boot(lambda i: f1("ENSEMBLE", i) - f1("Claude B0", i)),
           "ENSEMBLE - Claude only": boot(lambda i: f1("ENSEMBLE", i) - f1("Claude only (B0+X1+X2)", i)), "criteria": ok, "adopted": all(ok.values())}
    path = ROOT / "runs" / f"ensemble_e114_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(res, indent=2, default=lambda v: v.item()), encoding="utf-8")
    for n, r in s.items():
        for k, v in r.items():
            print(f"{n:14s} {k:24s}", {q: (round(z, 3) if isinstance(z, float) else z) for q, z in v.items() if q != "per_class_f1"})
    print({k: v for k, v in res.items() if k != "scores"}, e["per_class_f1"], "\nwrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.ensemble_e114")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    k = sub.add_parser("call")
    k.add_argument("--cap-usd", type=float, required=True)
    k.add_argument("--workers", type=int, default=4)
    sub.add_parser("analyse").add_argument("gpt")
    a = ap.parse_args(argv)
    {"freeze": cmd_freeze, "call": cmd_call, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
