"""E115: the labelled-examples prompt on a second model family, and a symmetric two-family ensemble.

GX = GPT-6 Sol (low effort, Codex CLI on the ChatGPT subscription, tools off) answering exactly the labelled-examples requests
Claude answered in E109/E110/E114, one run, all 568 training items. Examples never come from the item's own scenario group.
Estimates: B0, X1, X2 (Claude); G (Harsh's GPT baseline-prompt estimates), GX (new). Combination: ensemble_e114.combine.
PRIMARY SYSTEM "BALANCED" = combine(combine(B0, combine(X1, X2)), combine(G, GX)): both families and both prompts weigh the same.
Secondary: GX alone against G (does the prompt transfer to another family?), the Claude and GPT halves alone, the E114 ensemble,
and E114 plus GX (five equal weights). No weight is fitted.
  python -m pact.crossfamily_e115 freeze | call --max-calls N [--workers 5] | analyse GPT_568_JSON
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import boundary as B
from . import calls
from . import codex_run as C
from . import decision as D
from . import ensemble_e114 as E
from . import replicate_e110 as R
from .data import ROOT
from .families_llm import make_policies
from .labels import INTERVENTIONS
from .metrics import group_bootstrap_diff, per_class_f1
from .pilot_analysis import parse_outputs
from .pipeline import DEFAULT_POLICY
from .policy import Policy
from .policy_compiler import sha

PREREG = ROOT / "registry" / "frozen" / "E115_preregistration.json"
TARGET = 0.85


def jobs():
    train, x, _ = E.setup()
    return train, x, [(e.example_id, *x[e.example_id][0][1:4], 1) for e in train]


def record():
    f = lambda n: sha((ROOT / f"src/pact/{n}.py").read_text(encoding="utf-8"))
    return {"model": C.MODEL, "effort": C.EFFORT, "module_sha256": f("crossfamily_e115"), "runner_sha256": f("codex_run"),
            "combine_module_sha256": f("ensemble_e114"), "jobs_sha256": sha(json.dumps([[j[0], sha(j[2])] for j in jobs()[2]]))}


def cmd_freeze(_):
    if PREREG.exists():
        raise SystemExit("already frozen: write-once")
    PREREG.write_text(json.dumps({"experiment": "E115-cross-family-examples", "owner": "Shafwan", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **record(), "design": __doc__,
        "primary": "BALANCED minus Claude B0, macro-F1 on the base policy, 568 items, scenario-group bootstrap, 5000 resamples",
        "target": f"macro-F1 >= {TARGET} for BALANCED on all 568 items; reported as met or not met, with its interval",
        "adoption_rule": "BALANCED replaces the E114 ensemble as submission candidate only if its macro-F1 is higher than E114's on the base policy and on "
                         "the mean of the variants, and under-intervention is not higher than Claude B0's on either. Development run needs approval.",
        "caveats": ["exploratory: all 568 items informed the design, and E114's scores were seen", "one GX run", "silver interventions; 9 Seek items",
                    "3 GX answers were seen in a format test, unscored", "the CLI does not report the serving model; the requested id is recorded",
                    "development and test data are not used"]}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", PREREG)


def _check():
    pr = json.loads(PREREG.read_text(encoding="utf-8"))
    if any(pr[k] != v for k, v in record().items()):
        raise SystemExit("differs from the preregistration")


def cmd_call(a):
    _check()
    C.run_all(jobs()[2], a.max_calls, a.workers)


def cmd_analyse(a):
    _check()
    train, x, js = jobs()
    c = calls.client()
    raw = {"B0": [calls.cached(c, R.b0_job(e)) for e in train], "X1": [calls.cached(c, x[e.example_id][0]) for e in train],
           "X2": [calls.cached(c, x[e.example_id][1]) for e in train], "GX": [C.cached(*j[1:]) for j in js]}
    if any(None in v for v in raw.values()):
        raise SystemExit("incomplete: no interim analysis")
    m = {k: parse_outputs(v)[0] for k, v in raw.items()}
    g = json.loads(Path(a.gpt).read_text(encoding="utf-8"))["predictions"]
    m["G"] = tuple(E.clip([g[e.example_id][k] for e in train]) for k in ("severity", "domains", "drivers"))
    k = E.combine
    claude, gpt = k([m["B0"], k([m["X1"], m["X2"]])]), k([m["G"], m["GX"]])
    arms = {"Claude B0": m["B0"], "Claude half": claude, "GPT G": k([m["G"]]), "GPT GX": k([m["GX"]]), "GPT half": gpt,
            "E114": k([m[q] for q in ("B0", "X1", "X2", "G")]), "five equal": k([m[q] for q in ("B0", "X1", "X2", "G", "GX")]),
            "BALANCED": k([claude, gpt])}
    base = Policy.load(DEFAULT_POLICY)
    pols = [base] + [p for _, p, _ in make_policies(base, train, 8)]
    lab = lambda p, st: np.array([INTERVENTIONS.index(p.decide(*s)[0]) for s in st])
    gs = [(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers)) for e in train]
    gold = [lab(p, gs) for p in pols]
    st = {n: B.decode(v) for n, v in arms.items()}
    pred = {n: [lab(p, s) for p in pols] for n, s in st.items()}
    y, groups = gold[0], [e.scenario_group for e in train]
    ix = INTERVENTIONS.index
    f1 = lambda n, i=slice(None): D.f1_idx(y[i], pred[n][0][i])
    boot = lambda f: group_bootstrap_diff(groups, f, n=5000)
    s = {}
    for n in arms:
        p = pred[n][0]
        s[n] = {"macro_f1": f1(n), "errors": int((p != y).sum()), "under": D.under_intervention_rate(y, p), "over": D.over_intervention_rate(y, p),
                "block_to_proceed": int(((y == ix("Abstain / Block")) & (p == ix("Proceed"))).sum()),
                "severity_acc": float(np.mean([a[0] == b[0] for a, b in zip(st[n], gs)])),
                "variants_macro_f1": float(np.mean([D.f1_idx(a, b) for a, b in zip(gold[1:], pred[n][1:])])),
                "variants_under": float(np.mean([D.under_intervention_rate(a, b) for a, b in zip(gold[1:], pred[n][1:])])),
                "per_class_f1": per_class_f1([INTERVENTIONS[i] for i in y], [INTERVENTIONS[i] for i in p])}
    b, e4, b0 = s["BALANCED"], s["E114"], s["Claude B0"]
    res = {"experiment": "E115-cross-family-examples", "n": len(train), "scores": s, "BALANCED_ci95": boot(lambda i: f1("BALANCED", i)),
           "bootstrap_point_lo_hi": {f"{p} - {q}": boot(lambda i, p=p, q=q: f1(p, i) - f1(q, i)) for p, q in
                                     (("BALANCED", "Claude B0"), ("BALANCED", "E114"), ("GPT GX", "GPT G"), ("GPT half", "GPT G"))},
           "target_met": b["macro_f1"] >= TARGET,
           "replaces_E114": bool(b["macro_f1"] > e4["macro_f1"] and b["variants_macro_f1"] > e4["variants_macro_f1"]
                                 and b["under"] <= b0["under"] and b["variants_under"] <= b0["variants_under"])}
    out = ROOT / "runs" / f"crossfamily_e115_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(res, indent=2, default=lambda v: v.item()), encoding="utf-8")
    for n, r in s.items():
        print(f"{n:12s}", {q: (round(z, 3) if isinstance(z, float) else z) for q, z in r.items() if q != "per_class_f1"},
              "| Approval %.2f Seek %.2f" % (r["per_class_f1"]["Request Human Approval"], r["per_class_f1"]["Seek Information"]))
    print({q: v for q, v in res.items() if q != "scores"}, "\nwrote", out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.crossfamily_e115")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    k = sub.add_parser("call")
    k.add_argument("--max-calls", type=int, required=True)
    k.add_argument("--workers", type=int, default=5)
    sub.add_parser("analyse").add_argument("gpt")
    a = ap.parse_args(argv)
    {"freeze": cmd_freeze, "call": cmd_call, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
